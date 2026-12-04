"""Sampling metadata for veRL's interleaved GRPO rollout groups."""

import numpy as np
import torch


def choose_slots(rows, group_size, horizon, seed, step):
    if group_size < 2 or horizon < 1 or rows % group_size:
        raise ValueError("Expected complete GRPO groups and a positive response length")
    rng = np.random.default_rng([seed, step])
    slots = np.full((rows // group_size, group_size), -1, dtype=np.int64)
    groups = np.arange(len(slots))
    slots[groups, rng.integers(group_size, size=len(groups))] = rng.integers(horizon, size=len(groups))
    return slots.ravel()


def attach_weights(output, slots, group_size):
    # Before veRL balances the batch, rows are still contiguous by prompt.
    response_mask = output.batch["response_mask"]
    values = np.asarray(output.non_tensor_batch.pop("htrpo_weight"), dtype=np.float32)
    if len(values) != len(slots) or not np.all(np.isfinite(values) & (values > 0)):
        raise RuntimeError("Missing or invalid rollout correction")
    if np.any(values[slots < 0] != 1):
        raise RuntimeError("An on-policy response received a sampling correction")
    repeated = np.repeat(values.reshape(-1, group_size).prod(axis=1), group_size)
    weights = torch.as_tensor(repeated, device=response_mask.device)
    output.batch["rollout_is_weights"] = weights[:, None] * response_mask
    selected = slots >= 0
    lengths = response_mask.sum(-1).cpu().numpy()
    return {
        "sampling/slot_reached": float(np.mean(slots[selected] < lengths[selected])),
        "sampling/mean_abs_weight_change": float(np.abs(values[selected] - 1).mean()),
    }
