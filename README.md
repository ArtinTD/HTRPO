# HTRPO

This pilot compares a change in rollout sampling against GRPO-ClipHigher and DPPO-Binary-TV. All three use the same Qwen3-1.7B-Base checkpoint, trainable rank-16 output adapter, math reward, and veRL training loop. It is a small-model comparison, not a replication of Stable-RL's full training run.

Training uses the 5,586 level 3 through 5 problems in the MATH training split. Evaluation uses the 500 held-out MATH-500 problems with greedy decoding, without the proposed sampler. Each rollout batch has 16 prompts and a GRPO group size of eight. veRL makes four minibatch updates per rollout batch.

## Run on Hyak

From the repository directory:

```bash
bash setup-pilot.sh
sbatch pilot.slurm ours
```

Setup creates or reuses `/gscratch/cse/artin/envs/policy-po`, installs the pinned veRL patch, and prepares the model and data on CPU under `/gscratch/scrubbed/artin/HTRPO/pilot`. The Linux environment needs a CUDA toolkit compatible with the PyTorch 2.8 wheel if FlashAttention must be built from source. Training runs only inside a Slurm allocation. Use `grpo` or `dppo` instead of `ours` for a baseline; no baseline launches automatically.

## What changes

For each training prompt, select one response uniformly within its group and one position uniformly in the response budget. If generation reaches that position, let `p` be the current prefix's old-policy softmax and `B[a]` the fixed output feature for token `a`. Sample from a mixture of 90% `p` and 10% of the distribution proportional to `p[a] * norm(B[a] - sum_b p[b] B[b])`. Other tokens use ordinary policy sampling. The training log reports the fraction of selected positions reached and the mean absolute change in the group weight; an experiment that rarely reaches the position makes little change to GRPO.

vLLM returns the raw old-policy log probability, not the modified sampling log probability. The selected token's `p/q` weights the entire group's native GRPO loss after clipping because the advantages depend on all responses in the group. A response ending before its selected position gives weight one. Only the output projection is synchronized after updates; veRL owns worker startup, batching, generation, optimization, and shutdown.
