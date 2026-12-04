#!/bin/bash
#SBATCH --job-name=HTRPO
#SBATCH --account=jamiemmt
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH -c 12
#SBATCH --mem=80G
#SBATCH --time=12:00:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
source /mmfs1/home/artin/miniconda3/etc/profile.d/conda.sh
conda activate /gscratch/cse/artin/envs/policy-po
export HF_HOME=/gscratch/scrubbed/artin/.cache/huggingface
export HF_HUB_CACHE=/gscratch/scrubbed/artin/.cache/huggingface
export TORCH_HOME=/gscratch/scrubbed/artin/.cache/torch
export VLLM_CACHE_ROOT=/gscratch/scrubbed/artin/.cache/vllm
pilot=/gscratch/scrubbed/artin/HTRPO/pilot
export HTRPO_FEATURES=$pilot/features.pt
method=${1:?Choose ours, grpo or dppo}
shift
case "$method" in
    ours) method_args=('+actor_rollout_ref.rollout.engine_kwargs.vllm.logits_processors=["htrpo.processor:DesignProcessor"]') ;;
    grpo) method_args=() ;;
    dppo) method_args=(actor_rollout_ref.actor.policy_loss.loss_mode=dppo_tv actor_rollout_ref.actor.clip_ratio_high=0.2) ;;
    *) exit 2 ;;
esac

srun python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo algorithm.rollout_correction.bypass_mode=True \
    algorithm.rollout_correction.rollout_is=null algorithm.rollout_correction.rollout_rs=null \
    data.train_files="$pilot/train.parquet" data.val_files="$pilot/math500.parquet" \
    data.train_batch_size=16 data.max_prompt_length=1024 data.max_response_length=8192 \
    data.filter_overlong_prompts=True data.dataloader_num_workers=2 \
    actor_rollout_ref.model.path="$pilot/base" actor_rollout_ref.model.lora_adapter_path="$pilot/adapter" \
    actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=16 \
    'actor_rollout_ref.model.target_modules=[lm_head]' +actor_rollout_ref.model.lora.fixed_output_features=True \
    +actor_rollout_ref.model.lora.merge=True actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=False actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10000 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
    actor_rollout_ref.actor.loss_scale_factor=8192 +actor_rollout_ref.actor.use_rollout_log_probs=True \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=768 \
    actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.agent.num_workers=2 reward.num_workers=2 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False actor_rollout_ref.rollout.val_kwargs.n=1 \
    trainer.use_legacy_worker_impl=disable trainer.n_gpus_per_node="${SLURM_GPUS_ON_NODE:?}" trainer.nnodes=1 \
    trainer.project_name=HTRPO trainer.experiment_name="$method" 'trainer.logger=[console]' \
    trainer.default_local_dir="$pilot/runs/$method-$SLURM_JOB_ID" trainer.val_before_train=False \
    trainer.total_training_steps=25 trainer.test_freq=25 trainer.save_freq=25 "${method_args[@]}" "$@"
