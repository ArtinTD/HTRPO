import os

import torch
from vllm.v1.sample.logits_processor import LogitsProcessor, process_dict_updates

from .sampling import SparseProposal


_sampler = None


class DesignProcessor(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        global _sampler
        features = torch.load(os.environ["HTRPO_FEATURES"], map_location=device, weights_only=True)
        self.sampler = _sampler = SparseProposal(features)
        self.active = {}

    def is_argmax_invariant(self):
        return False

    def update_state(self, update):
        def new_request(params, prompt, tokens):
            extra = params.extra_args or {}
            if "record_id" not in extra or extra["intervention"] < 0:
                return None
            if params.temperature != 1 or params.top_p != 1 or params.top_k != -1 or params.repetition_penalty != 1:
                raise ValueError("Design sampling requires unmodified softmax probabilities.")
            return extra["record_id"], extra["intervention"], tokens

        process_dict_updates(self.active, update, new_request)

    def apply(self, logits):
        return self.sampler.apply(logits, self.active)


def intervention_weight(request_id, token):
    if _sampler is None:
        raise RuntimeError("The sampler is not loaded in the vLLM worker")
    return _sampler.weights({request_id: token})[request_id]
