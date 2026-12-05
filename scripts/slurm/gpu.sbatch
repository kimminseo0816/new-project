#!/bin/bash
# Run one python command on one GPU, with everything already downloaded (offline).
# Submit from the project root:
#   sbatch scripts/slurm/gpu.sbatch <env> <script and arguments>
#   sbatch scripts/slurm/gpu.sbatch llada scripts/score_blimp.py table llada --dtype fp32
#
#SBATCH --job-name=np-gpu
#SBATCH --partition=a100,h100,h100-mn
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gpu-%j.log

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export HF_HOME="${HF_HOME:-/mnt/cepheid/cache/huggingface}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
env=$1; shift
echo "host: $(hostname)  start: $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
echo "##### $*  (env: $env)"
"$HOME/envs/$env/bin/python" "$@" 2>&1 | grep -vE 'Warning|warnings.warn'
code=${PIPESTATUS[0]}
echo "##### exit code: $code   done: $(date)"
exit $code
