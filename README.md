# HTRPO

This pilot compares a change in rollout sampling against GRPO-ClipHigher and DPPO-Binary-TV. All three use the same Qwen3-1.7B-Base checkpoint, trainable rank-16 output adapter, math reward, and veRL training loop. It is a small-model comparison, not a replication of Stable-RL's full training run.

Training uses the 5,586 level 3 through 5 problems in the MATH training split. Evaluation uses the 500 held-out MATH-500 problems with greedy decoding, without the proposed sampler. Each rollout batch has 16 prompts and a GRPO group size of eight. veRL makes four minibatch updates per rollout batch.

## Run on Hyak

From the repository directory, with the usual Hugging Face cache exports and Python 3.11, install into a fresh virtual environment and prepare the data and model on CPU:

```bash
python3.11 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements-pilot.txt && git -C "$VIRTUAL_ENV/src/verl" apply "$PWD/verl-0.7.1.patch" && python -m pip install --no-build-isolation flash-attn==2.8.3 && python -m htrpo.prepare_pilot /gscratch/scrubbed/artin/HTRPO/pilot
```

Inside your GPU allocation, with the same environment activated, run:

```bash
python -m verl.trainer.main_ppo --config-path "$PWD/config" --config-name ours
```

If FlashAttention must be built from source, installation needs a CUDA toolkit compatible with the PyTorch 2.8 wheel.

## What changes

For each training prompt, select one response uniformly within its group and one position uniformly in the response budget. If generation reaches that position, let `p` be the current prefix's old-policy softmax and `B[a]` the fixed output feature for token `a`. Sample from a mixture of 90% `p` and 10% of the distribution proportional to `p[a] * norm(B[a] - sum_b p[b] B[b])`. Other tokens use ordinary policy sampling. The training log reports the fraction of selected positions reached and the mean absolute change in the group weight; an experiment that rarely reaches the position makes little change to GRPO.

vLLM returns the raw old-policy log probability, not the modified sampling log probability. The selected token's `p/q` weights the entire group's native GRPO loss after clipping because the advantages depend on all responses in the group. A response ending before its selected position gives weight one. Only the output projection is synchronized after updates; veRL owns worker startup, batching, generation, optimization, and shutdown.
