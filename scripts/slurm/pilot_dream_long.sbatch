#!/bin/bash
# Pilot for the Dream runs and the long-sentence (direct) runs: small samples only.
# Submit from the project root:  sbatch scripts/slurm/pilot_dream_long.sbatch
# A failing step does not stop the later steps; each step prints its exit code.
#
#SBATCH --job-name=np-pilot
#SBATCH --partition=a100,h100,h100-mn
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/pilot-%j.log

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export HF_HOME="${HF_HOME:-/mnt/cepheid/cache/huggingface}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
echo "host: $(hostname)  start: $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

step() {
    env=$1; shift
    echo; echo "##### $*  (env: $env)"
    "$HOME/envs/$env/bin/python" "$@" 2>&1 | grep -vE 'Warning|warnings.warn'
    echo "##### exit code: ${PIPESTATUS[0]}   $(date)"
}

step dream scripts/check_dream_shift.py 40
step dream scripts/score_blimp.py table dream --subset dev --sample 200 --start bos,eos --end eos --run-name pilot_table_dream
step dream scripts/score_direct.py dream --subset dev --per-paradigm 3 --mc-k 128 --run-name pilot_direct_dream
step llada scripts/score_direct.py llada --subset dev --per-paradigm 3 --mc-k 128 --run-name pilot_direct_llada
echo "done: $(date)"
