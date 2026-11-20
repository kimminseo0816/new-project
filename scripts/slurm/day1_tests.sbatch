#!/bin/bash
# T4, T5, T6 of test_plan_2026-11-17.md on one GPU.
# Submit from the project root:  mkdir -p logs && sbatch scripts/slurm/day1_tests.sbatch
# A failing step does not stop the later steps; each step prints its exit code.
#
#SBATCH --job-name=np-day1
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/day1-%j.log

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export HF_HOME="${HF_HOME:-/mnt/cepheid/cache/huggingface}"
export HF_HUB_OFFLINE=1            # everything is already downloaded
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
ENVS="$HOME/envs"

echo "host: $(hostname)  start: $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv

step() {  # step <env> <script> <model>
    echo; echo "##### $2 $3  (env: $1)  $(date +%T)"
    "$ENVS/$1/bin/python" "scripts/$2.py" "$3" 2>&1
    echo "##### exit code: $?"
}

for e in dream llada; do
    "$ENVS/$e/bin/python" -c "import torch, transformers; print('$e env:', torch.__version__, transformers.__version__, torch.cuda.is_available())"
done

# T4
step dream token_stats qwen
step dream token_stats dream
step llada token_stats llada
# T5
step dream smoke_test gpt2
step dream smoke_test qwen
step dream smoke_test dream
step llada smoke_test llada
# T6
step dream throughput qwen
step dream throughput dream
step llada throughput llada

echo; echo "done: $(date)"
