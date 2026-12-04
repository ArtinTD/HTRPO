"""Frozen-backbone policies with an exact linear output adapter."""

import torch
from peft import LoraConfig, PeftModel, get_peft_model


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

