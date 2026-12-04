"""Frozen-backbone policies with an exact linear output adapter."""

from collections.abc import Sequence

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.utils.rnn import pad_sequence


@torch.no_grad()
def rollout_head_weight(head):
    """Materialize the output weight once per rollout batch without modifying the actor."""
    from torch.distributed.tensor import DTensor

    def full(weight):
        return weight.full_tensor() if isinstance(weight, DTensor) else weight

    weight = full(head.base_layer.weight)
    a = full(head.lora_A["default"].weight).to(weight)
    b = full(head.lora_B["default"].weight).to(weight)
    return torch.addmm(weight, b, a, alpha=head.scaling["default"])


def create_adapter(
    model: torch.nn.Module, rank: int = 16, seed: int = 0
) -> tuple[PeftModel, torch.Tensor]:
    """Return an output-only PEFT model and independent CPU FP32 token features.

    Base weights retain their dtype and any input/output weight sharing. Both
    LoRA factors are FP32, but only A is trainable. Keep the adapter unmerged
    when the base embeddings are tied: merging would also change the backbone.
    """
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if isinstance(model, PeftModel):
        raise ValueError("create_adapter expects a base model without PEFT adapters")

    weight = model.get_output_embeddings().weight
    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.randn(
        weight.shape[1], rank, generator=generator, dtype=torch.float32
    ) / rank**0.5
    with torch.no_grad():
        # logits = W h + B A h, with fixed B = W U / sqrt(rank).
        features = (weight.float() @ projection.to(weight.device)).cpu()

    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules=["lm_head"],
            r=rank,
            lora_alpha=rank,
            lora_dropout=0.0,
            bias="none",
        ),
        autocast_adapter_dtype=True,
    )
    head = model.get_output_embeddings()
    head.lora_A["default"].float()
    head.lora_B["default"].float()
    with torch.no_grad():
        head.lora_A["default"].weight.zero_()
        head.lora_B["default"].weight.copy_(features)
    model.requires_grad_(False)
    head.lora_A["default"].weight.requires_grad_(True)
    return model.eval(), features


@torch.no_grad()
def hidden_states(
    model: torch.nn.Module,
    prompts: Sequence[Sequence[int]],
    completions: Sequence[Sequence[int]],
    pad_token_id: int,
    microbatchsize: int = 2,
) -> list[torch.Tensor]:
    """Cache completion-prefix states as independent CPU BF16 [tokens, hidden].

    Inputs are unpadded token-ID sequences. Every supplied completion token,
    including EOS, has a state; EOS is not appended or removed. Empty
    completions produce empty tensors. Prompts must contain at least one token.
    """
    if len(prompts) != len(completions):
        raise ValueError("prompts and completions must have the same length")
    if any(len(prompt) == 0 for prompt in prompts):
        raise ValueError("prompts must be nonempty")
    if (
        not isinstance(microbatchsize, int)
        or isinstance(microbatchsize, bool)
        or microbatchsize <= 0
    ):
        raise ValueError("microbatchsize must be a positive integer")

    base = model.get_base_model() if isinstance(model, PeftModel) else model
    backbone = base.base_model
    device = base.get_input_embeddings().weight.device
    modes = [(module, module.training) for module in backbone.modules()]
    backbone.eval()
    cached = []
    try:
        for start in range(0, len(prompts), microbatchsize):
            batch_prompts = prompts[start : start + microbatchsize]
            batch_completions = completions[start : start + microbatchsize]
            sequences = [
                torch.tensor(list(prompt) + list(completion[:-1]), dtype=torch.long)
                for prompt, completion in zip(batch_prompts, batch_completions)
            ]
            input_ids = pad_sequence(
                sequences, batch_first=True, padding_value=pad_token_id
            ).to(device)
            lengths = torch.tensor([len(sequence) for sequence in sequences], device=device)
            attention_mask = torch.arange(input_ids.shape[1], device=device)[None, :] < lengths[:, None]
            output = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
            ).last_hidden_state
            for row, (prompt, completion) in enumerate(zip(batch_prompts, batch_completions)):
                # Position len(prompt)-1 predicts the first completion token.
                offset = len(prompt) - 1
                cached.append(
                    output[row, offset : offset + len(completion)].to(
                        device="cpu", dtype=torch.bfloat16, copy=True
                    )
                )
    finally:
        for module, training in modes:
            module.training = training
    return cached


def chosen_logprobs(
    model: torch.nn.Module, hidden: torch.Tensor, labels: torch.Tensor | Sequence[int]
) -> torch.Tensor:
    """Score fixed states with the active head; callers may chunk the token axis.

    Log normalization is FP32. PEFT retains its standard base-dtype output
    rounding, including for a BF16 base, so scores agree with full forwards.
    """
    head = model.get_output_embeddings()
    states = hidden.detach().to(device=head.weight.device, dtype=head.weight.dtype)
    targets = torch.as_tensor(labels, device=head.weight.device, dtype=torch.long)
    if targets.shape != states.shape[:-1]:
        raise ValueError("labels must match the leading dimensions of hidden")
    logits = head(states).float()
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
