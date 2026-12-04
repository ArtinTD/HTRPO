# HTRPO

This pilot compares a change in rollout sampling against GRPO-ClipHigher and DPPO-Binary-TV. All three use the same Qwen3-1.7B-Base checkpoint, trainable rank-16 output adapter, math reward, and veRL training loop. It is a small-model comparison, not a replication of Stable-RL's full training run.

Training uses the 5,586 level 3 through 5 problems in the MATH training split. Evaluation uses the 500 held-out MATH-500 problems with greedy decoding, without the proposed sampler. Each rollout batch has 16 prompts and a GRPO group size of eight. veRL makes four minibatch updates per rollout batch.

## Run on Hyak

From the repository directory, create the Conda environment and install the dependencies:

```bash
conda create -y -p /gscratch/cse/artin/envs/policy-po python=3.11 pip && conda activate /gscratch/cse/artin/envs/policy-po && python -m pip install -r requirements.txt
```

If that Python 3.11 environment already exists, activate it and run only the pip command. The requirements include the patched veRL wheel and a prebuilt FlashAttention wheel for Linux x86-64, CUDA 12, and PyTorch 2.8.

Inside your GPU allocation, with the Conda environment active and the usual Hugging Face cache exports, run:

```bash
python -m htrpo.train
```

The launcher uses Hugging Face Hub for the pinned Qwen checkpoint and Datasets for MATH. Existing pilot Parquet files are reused; missing splits are formatted on first use. To use a local Qwen checkpoint, pass `actor_rollout_ref.model.path=/path/to/checkpoint`. The actor initializes the output adapter from the loaded model; the base checkpoint is not rewritten.

## What changes

For each training prompt, select one response uniformly within its group and one position uniformly in the response budget. If generation reaches that position, let `p` be the current prefix's old-policy softmax and `B[a]` the fixed output feature for token `a`. Sample from a mixture of 90% `p` and 10% of the distribution proportional to `p[a] * norm(B[a] - sum_b p[b] B[b])`. Other tokens use ordinary policy sampling. The training log reports the fraction of selected positions reached and the mean absolute change in the group weight; an experiment that rarely reaches the position makes little change to GRPO.

vLLM returns the raw old-policy log probability, not the modified sampling log probability. The selected token's `p/q` weights the entire group's native GRPO loss after clipping because the advantages depend on all responses in the group. A response ending before its selected position gives weight one. Only the output projection is synchronized after updates; veRL owns worker startup, batching, generation, optimization, and shutdown.
