# HTRPO

This pilot compares a change in rollout sampling against GRPO-ClipHigher and DPPO-Binary-TV. All three use the same Qwen3-1.7B-Base checkpoint, trainable rank-16 output adapter, math reward, and veRL training loop. It is a small-model comparison, not a replication of Stable-RL's full training run.

Training uses the 5,586 level 3 through 5 problems in the MATH training split. Evaluation uses the 500 held-out MATH-500 problems with greedy decoding, without the proposed sampler. Each rollout batch has 16 prompts and a GRPO group size of eight. veRL makes four minibatch updates per rollout batch.

## Run

The pilot needs Linux x86-64 with glibc 2.28 or newer (`ldd --version`), an NVIDIA GPU, and Python 3.11. From the repository directory, install the dependencies into a Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
```

Besides this package, that installs the patched veRL wheel and FlashAttention 2.8.3, which veRL's actor needs: by default it loads the model with `flash_attention_2` and packs sequences without padding using FlashAttention's functions. FlashAttention's official binary for PyTorch 2.8 requires glibc 2.32, so the requirement pins a hash-checked manylinux_2_28 build of the same release for PyTorch 2.8, CUDA 12.8, and Python 3.11 from [mjun0812/flash-attention-prebuild-wheels](https://github.com/mjun0812/flash-attention-prebuild-wheels). No compiler or CUDA toolkit is needed.

Then, from the repository directory, run:

```bash
python -m htrpo.train
```

The launcher uses Hugging Face Hub for the pinned Qwen checkpoint and Datasets for MATH. It writes the MATH splits to `data/` on first use and reuses them afterwards; pass `data.train_files=...` and `data.val_files=...` to keep them elsewhere. To use a local Qwen checkpoint, pass `actor_rollout_ref.model.path=/path/to/checkpoint`. The actor initializes the output adapter from the loaded model; the base checkpoint is not rewritten. veRL does not detect GPUs; the config sets `trainer.n_gpus_per_node: 1` for the pilot's single GPU.

The baselines are the same command with veRL overrides. Both turn off the sampler. DPPO-Binary-TV uses the TV threshold 0.15 from veRL's DPPO example (`examples/dppo_trainer/run_qwen30b_dppo.sh` in veRL 0.7.1):

```bash
python -m htrpo.train trainer.experiment_name=grpo actor_rollout_ref.rollout.engine_kwargs.vllm.logits_processors=null
python -m htrpo.train trainer.experiment_name=dppo actor_rollout_ref.rollout.engine_kwargs.vllm.logits_processors=null \
    actor_rollout_ref.actor.policy_loss.loss_mode=dppo_tv \
    actor_rollout_ref.actor.clip_ratio_low=0.15 actor_rollout_ref.actor.clip_ratio_high=0.15
```

Each run writes checkpoints and the sampler's token features to veRL's default `checkpoints/HTRPO/<experiment_name>`. veRL resumes from the latest checkpoint there; pass `trainer.resume_mode=disable` or a new `trainer.experiment_name` to start over.

The tests need pytest, which training does not: `python -m pip install -e '.[test]' && python -m pytest`.

## What changes

For each training prompt, select one response uniformly within its group and one position uniformly in the response budget. If generation reaches that position, let `p` be the current prefix's old-policy softmax and `B[a]` the fixed output feature for token `a`. Sample from a mixture of 90% `p` and 10% of the distribution proportional to `p[a] * norm(B[a] - sum_b p[b] B[b])`. Other tokens use ordinary policy sampling. The training log reports the fraction of selected positions reached and the mean absolute change in the group weight; an experiment that rarely reaches the position makes little change to GRPO.

vLLM returns the raw old-policy log probability, not the modified sampling log probability. The selected token's `p/q` weights the entire group's native GRPO loss after clipping because the advantages depend on all responses in the group. A response ending before its selected position gives weight one. Only the output projection is synchronized after updates; veRL owns worker startup, batching, generation, optimization, and shutdown.
