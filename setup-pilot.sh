#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source /mmfs1/home/artin/miniconda3/etc/profile.d/conda.sh
env_dir=/gscratch/cse/artin/envs/policy-po
scratch=/gscratch/scrubbed/artin
export HF_HOME=$scratch/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME
export TORCH_HOME=$scratch/.cache/torch
export VLLM_CACHE_ROOT=$scratch/.cache/vllm

if [[ ! -x "$env_dir/bin/python" ]]; then
    conda create -y -p "$env_dir" python=3.11
fi
conda activate "$env_dir"
verl=$scratch/HTRPO/verl-0.7.1
if [[ ! -d "$verl/.git" ]]; then
    git clone --depth 1 --branch v0.7.1 https://github.com/verl-project/verl.git "$verl"
fi
[[ "$(git -C "$verl" rev-parse HEAD)" == bec9ef74768dd201881cd4e54cd0385e87caae27 ]]
if ! git -C "$verl" apply --reverse --check "$PWD/verl-0.7.1.patch" 2>/dev/null; then
    git -C "$verl" apply "$PWD/verl-0.7.1.patch"
fi
python -m pip install -e . -e "$verl" ninja packaging
python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip check
python -m htrpo.prepare_pilot "$scratch/HTRPO/pilot"
