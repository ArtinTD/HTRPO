import torch

from .objectives import behavior_ratio


class SparseProposal:
    def __init__(self, features, mixture=0.1):
        self.features = features.float()
        self.norm2 = self.features.square().sum(-1)
        self.mixture = mixture
        self.ratios = {}
        self.pending = {}

    def apply(self, logits, active):
        # vLLM appends the sampled ID before the next decode. Keep one scalar from then on.
        for key, (slot, tokens) in tuple(self.pending.items()):
            if len(tokens) > slot:
                self.ratios[key] = self.ratios[key][tokens[slot]].clone()
                del self.pending[key]
        selected = [(row, key) for row, (key, slot, tokens) in active.items() if len(tokens) == slot]
        if not selected or self.mixture == 0:
            return logits
        rows, keys = zip(*selected)
        rows = list(rows)
        scores = logits[rows]
        ratio = behavior_ratio(scores, self.features, self.mixture, self.norm2)
        logits[rows] = scores + ratio.log()
        self.ratios.update(zip(keys, ratio.unbind()))
        self.pending.update((key, active[row][1:]) for row, key in selected)
        return logits

    def weights(self, tokens):
        """tokens maps reached request IDs to the single token drawn from the mixture."""
        if not tokens:
            return {}
        if self.mixture == 0:
            return dict.fromkeys(tokens, 1.)
        values = []
        for key, token in tokens.items():
            ratio = self.ratios.pop(key)
            values.append(ratio[token] if self.pending.pop(key, None) is not None else ratio)
        weights = torch.stack(values)
        return dict(zip(tokens, weights.reciprocal().tolist()))
