import math

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from htrpo.model import create_adapter, rollout_head_weight


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=[(Qwen2Config, Qwen2ForCausalLM), (Qwen3Config, Qwen3ForCausalLM)],
                ids=["qwen2", "qwen3"])
def architecture(request):
    return request.param


def make_model(architecture, *, tied=False, dtype=torch.float32, dropout=0.0):
    config_class, model_class = architecture
    config = config_class(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
        attention_dropout=dropout,
        tie_word_embeddings=tied,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        return model_class(config).to(dtype=dtype).eval()


def set_nonzero_adapter(model):
    weight = model.get_output_embeddings().lora_A["default"].weight
    with torch.no_grad():
        weight.copy_(torch.randn(weight.shape, generator=torch.Generator().manual_seed(23)) * 0.2)


def test_rollout_uses_same_head_as_actor():
    model, _ = create_adapter(make_model((Qwen3Config, Qwen3ForCausalLM)), rank=3)
    set_nonzero_adapter(model)
    head = model.get_output_embeddings()
    x = torch.randn(4, head.in_features)
    torch.testing.assert_close(x @ rollout_head_weight(head).T, head(x))
    assert not head.merged


def test_native_first_sync_loads_backbone_then_only_head(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import verl.workers.engine.fsdp.transformer_impl as fsdp

    monkeypatch.setenv("HTRPO_FEATURES", str(tmp_path / "features.pt"))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(fsdp, "load_fsdp_model_to_gpu", lambda model: None)
    monkeypatch.setattr(fsdp, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(fsdp, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    cfg = SimpleNamespace(lora={"fixed_output_features": True, "merge": True}, lora_rank=3)
    engine = SimpleNamespace(model_config=cfg, _is_offload_param=False, _qat_enabled=False)
    arch = (Qwen3Config, Qwen3ForCausalLM)
    engine.module = fsdp.FSDPEngine._build_lora_module(engine, make_model(arch, tied=True))
    head = engine.module.get_output_embeddings()
    torch.testing.assert_close(torch.load(tmp_path / "features.pt", weights_only=True), head.lora_B["default"].weight)
    rollout = make_model(arch, tied=False)
    x = torch.tensor([[1, 5, 2]])
    for initialized in (False, True):
        set_nonzero_adapter(engine.module)
        with torch.no_grad():
            head.lora_A["default"].weight.mul_(2 if initialized else 1)
        stream, _ = fsdp.FSDPEngine.get_per_tensor_param(engine, base_sync_done=initialized)
        weights = dict(stream)
        if initialized:
            assert set(weights) == {"lm_head.weight"}
        rollout.load_state_dict(weights, strict=not initialized)
        torch.testing.assert_close(rollout(x).logits, engine.module.eval()(x).logits)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rank", [3, 16])
def test_adapter_initialization_and_frozen_weights(architecture, tied, dtype, rank):
    base = make_model(architecture, tied=tied, dtype=dtype)
    weight = base.get_output_embeddings().weight
    before = weight.detach().clone()
    tokens = torch.tensor([[1, 5, 8, 2]])
    with torch.no_grad():
        original_logits = base(tokens).logits
    model, features = create_adapter(base, rank=rank, seed=31)
    head = model.get_output_embeddings()
    assert isinstance(model, PeftModel)
    assert not model.training
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable == ["base_model.model.lm_head.lora_A.default.weight"]
    assert head.base_layer.weight is weight
    assert (model.get_input_embeddings().weight is weight) == tied
    assert model.config.tie_word_embeddings == tied
    assert head.weight.dtype == dtype
    assert head.lora_A["default"].weight.dtype == torch.float32
    assert head.lora_B["default"].weight.dtype == torch.float32
    assert torch.count_nonzero(head.lora_A["default"].weight) == 0
    assert features.shape == (41, rank)
    assert features.device.type == "cpu" and features.dtype == torch.float32
    assert not features.requires_grad
    assert features.data_ptr() != head.lora_B["default"].weight.data_ptr()
    projection = torch.randn(32, rank, generator=torch.Generator().manual_seed(31)) / math.sqrt(rank)
    torch.testing.assert_close(features, before.float() @ projection, rtol=0, atol=0)
    torch.testing.assert_close(head.lora_B["default"].weight, features, rtol=0, atol=0)
    torch.testing.assert_close(weight, before, rtol=0, atol=0)
    torch.testing.assert_close(model(tokens).logits, original_logits, rtol=0, atol=0)
    config = model.peft_config["default"]
    assert config.target_modules == {"lm_head"}
    assert config.r == config.lora_alpha == rank
    assert config.lora_dropout == 0 and config.bias == "none"
    assert head.scaling["default"] == 1


def test_default_rank_and_local_projection_seed(architecture):
    first, features = create_adapter(make_model(architecture), seed=7)
    assert first.peft_config["default"].r == 16
    torch.rand(29)
    _, repeated = create_adapter(make_model(architecture), seed=7)
    _, different = create_adapter(make_model(architecture), seed=8)
    torch.testing.assert_close(features, repeated, rtol=0, atol=0)
    assert not torch.equal(features, different)


@pytest.mark.parametrize("tied", [False, True])
def test_exact_linear_logits_and_centered_feature_gradient(architecture, tied):
    model, features = create_adapter(make_model(architecture, tied=tied), rank=5, seed=11)
    set_nonzero_adapter(model)
    head = model.get_output_embeddings()
    adapter = head.lora_A["default"].weight
    hidden = torch.randn(4, 32, generator=torch.Generator().manual_seed(41), requires_grad=True)
    labels = torch.tensor([3, 11, 19, 2])
    logits = hidden.detach() @ head.weight.T + (hidden.detach() @ adapter.T) @ features.T
    torch.testing.assert_close(head(hidden.detach()), logits, rtol=1e-6, atol=1e-7)
    selected = head(hidden.detach()).float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    expected = logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    assert selected.dtype == torch.float32
    torch.testing.assert_close(selected, expected, rtol=1e-6, atol=1e-6)
    probabilities = logits.detach().softmax(-1)
    for row in range(len(labels)):
        actual = torch.autograd.grad(selected[row], adapter, retain_graph=True)[0]
        centered = features[labels[row]] - probabilities[row] @ features
        expected_gradient = torch.outer(centered, hidden[row].detach())
        torch.testing.assert_close(actual, expected_gradient, rtol=2e-5, atol=2e-7)
    selected.sum().backward()
    assert hidden.grad is None
    assert all(parameter.grad is None for parameter in model.parameters() if parameter is not adapter)


@pytest.mark.parametrize("tied", [False, True])
def test_standard_peft_serialization_keeps_fp32_factors(architecture, tied, tmp_path):
    model, _ = create_adapter(make_model(architecture, tied=tied, dtype=torch.bfloat16), rank=3, seed=5)
    set_nonzero_adapter(model)
    model.save_pretrained(tmp_path, save_embedding_layers=False)
    weights = load_file(tmp_path / "adapter_model.safetensors")
    assert set(weights) == {"base_model.model.lm_head.lora_A.weight", "base_model.model.lm_head.lora_B.weight"}
    assert all(weight.dtype == torch.float32 for weight in weights.values())
    loaded = PeftModel.from_pretrained(make_model(architecture, tied=tied, dtype=torch.bfloat16), tmp_path)
    tokens = torch.tensor([[1, 9, 12, 2]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(tokens).logits, model(tokens).logits, rtol=0, atol=0)
    assert (loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight) == tied


@pytest.mark.parametrize("rank", [0, -1, 1.5, True])
def test_invalid_rank(architecture, rank):
    with pytest.raises(ValueError, match="rank"):
        create_adapter(make_model(architecture), rank=rank)


def test_rejects_model_with_adapter(architecture):
    model, _ = create_adapter(make_model(architecture))
    with pytest.raises(ValueError, match="base model"):
        create_adapter(model)
