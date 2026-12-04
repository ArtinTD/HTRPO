import torch


def proposal_ratio(logits, features, feature_norm2=None):
    probabilities = logits.float().softmax(-1)
    features = features.float()
    if feature_norm2 is None:
        feature_norm2 = features.square().sum(-1)
    center = probabilities @ features
    distances = (feature_norm2
                 + center.square().sum(-1, keepdim=True)
                 - 2 * (center @ features.T)).clamp_min(0).sqrt()
    mean_distance = (probabilities * distances).sum(-1, keepdim=True)
    return torch.where(mean_distance > 1e-12,
                       distances / mean_distance.clamp_min(1e-12), 1.)


def behavior_ratio(logits, features, mixture, feature_norm2=None):
    """Return q / pi_old at the selected position."""
    if not 0 <= mixture < 1:
        raise ValueError("mixture must be in [0, 1)")
    if mixture == 0:
        return torch.ones_like(logits, dtype=torch.float32)
    return (1 - mixture) + mixture * proposal_ratio(logits, features, feature_norm2)


