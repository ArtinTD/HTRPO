import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo.core_algos import get_policy_loss_fn

from htrpo.verl_hooks import attach_weights, choose_slots


def test_slots_follow_native_interleaving():
    slots = choose_slots(128, 8, 32, 17, 1).reshape(-1, 8)
    assert np.all((slots >= 0).sum(1) == 1)
    assert np.all(slots < 32)
    np.testing.assert_array_equal(slots.ravel(), choose_slots(128, 8, 32, 17, 1))
    assert not np.array_equal(slots.ravel(), choose_slots(128, 8, 32, 17, 2))


@pytest.mark.parametrize("mode", ["vanilla", "dppo_tv"])
def test_group_weight_through_native_loss(mode):
    mask = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1]])
    data = DataProto.from_dict(tensors={"response_mask": mask},
                               non_tensors={"htrpo_weight": np.array([0.7, 1., 1., 1.])})
    metrics = attach_weights(data, np.array([1, -1, 1, -1]), 2)
    assert metrics["sampling/slot_reached"] == .5
    # Reorder as the trainer may do before dispatching to actor workers.
    data.reorder(torch.tensor([0, 2, 1, 3]))
    mask = data.batch["response_mask"]
    old = torch.full(mask.shape, -1.)
    current = (old + torch.tensor([[.4, .1], [0., .1], [.04, -.4], [-.1, .4]])).requires_grad_()
    adv = torch.tensor([[1., 1.], [1., 1.], [-1., -1.], [-1., -1.]])
    config = OmegaConf.create(dict(clip_ratio=.2, clip_ratio_low=.2, clip_ratio_high=.28,
                                   global_batch_info={"loss_scale_factor": 2}))
    native = get_policy_loss_fn(mode)
    loss, _ = native(old, current, adv, mask, "seq-mean-token-sum-norm", config, data.batch["rollout_is_weights"])
    expected = 0.
    for rows, weight in [([0, 2], .7), ([1, 3], 1.)]:
        group_loss, _ = native(old[rows], current[rows], adv[rows], mask[rows], "seq-mean-token-sum-norm", config)
        expected += weight * group_loss / 2
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, current)[0], torch.autograd.grad(expected, current)[0])
