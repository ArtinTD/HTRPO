import itertools
import math

import pytest
import torch

from htrpo.objectives import behavior_ratio, proposal_ratio
from htrpo.sampling import SparseProposal


def test_proposal_uses_exact_linear_score():
    features = torch.tensor([[0., 0.], [0., 0.], [1., 0.], [0., 1.]])
    logits = torch.tensor([0., .1, -.3, .4])
    p = logits.softmax(0)
    expected = (features - p @ features).norm(dim=1)
    expected /= (p * expected).sum()
    torch.testing.assert_close(proposal_ratio(logits, features), expected)
    torch.testing.assert_close(proposal_ratio(logits, torch.zeros_like(features)), torch.ones(4))
    assert (p * expected).sum().item() == pytest.approx(1.)


def test_behavior_mixture_and_recovery_of_old_expectation():
    logits = torch.tensor([-4., 1., 2.])
    features = torch.tensor([[1., 0.], [0., 0.], [0., .1]])
    p = logits.softmax(-1)
    ratio = behavior_ratio(logits, features, .1)
    q = p * ratio
    torch.testing.assert_close(q.sum(), torch.tensor(1.))
    assert (q - p).abs().sum() / 2 <= .1
    assert ratio.reciprocal().max() <= 1 / .9
    torch.testing.assert_close(q / ratio, p)
    torch.testing.assert_close(behavior_ratio(logits, features, 0.), torch.ones_like(p))


def test_conditional_group_weight_recovers_every_group_probability_including_eos():
    old = torch.tensor([.7, .3])
    features = torch.tensor([[0.], [1.]])
    sampler = SparseProposal(features)
    trajectories = [(1,), (0, 1), (0, 0)]
    for group in itertools.product(trajectories, repeat=2):
        density = math.prod(float(old[list(y)].prod()) for y in group)
        for member, slot in itertools.product(range(2), repeat=2):
            behavior = 1.
            reached = {}
            for i, y in enumerate(group):
                for t, token in enumerate(y):
                    logits = old.log()[None].clone()
                    active = {0: (i, slot, y[:t])} if i == member else {}
                    behavior *= float(sampler.apply(logits, active).softmax(-1)[0, token])
                    if i == member and t == slot:
                        reached[i] = token
            weight = sampler.weights(reached).get(member, 1.)
            assert behavior * weight == pytest.approx(density)
            assert not sampler.ratios


def test_sparse_kernel_only_scores_the_selected_row(monkeypatch):
    from htrpo import sampling
    sizes = []
    def record(logits, *args):
        sizes.append(len(logits))
        return behavior_ratio(logits, *args)
    monkeypatch.setattr(sampling, "behavior_ratio", record)
    sampler = SparseProposal(torch.tensor([[0.], [1.]]))
    logits = torch.randn(8, 2)
    original = logits.clone()
    sampler.apply(logits, {1: ("first", 3, []), 4: ("second", 2, [0])})
    assert not sizes
    sampler.apply(logits, {1: ("first", 3, []), 4: ("second", 2, [0, 1])})
    assert sizes == [1]
    torch.testing.assert_close(logits[[0, 1, 2, 3, 5, 6, 7]], original[[0, 1, 2, 3, 5, 6, 7]])


def test_record_compacts_after_decode_and_returns_eos_weight():
    sampler = SparseProposal(torch.tensor([[0.], [1.]]))
    scores = torch.tensor([[2., .1], [-.1, .3]])
    expected = behavior_ratio(scores, sampler.features, sampler.mixture).reciprocal()
    first, last = [], []
    sampler.apply(scores.clone(), {0: ("a", 0, first), 1: ("b", 0, last)})
    first.append(1)
    sampler.apply(scores.clone(), {0: ("a", 0, first)})
    assert sampler.ratios["a"].ndim == 0
    assert sampler.weights({"a": 1, "b": 0}) == pytest.approx({"a": expected[0, 1].item(), "b": expected[1, 0].item()})
    assert not sampler.ratios and not sampler.pending
