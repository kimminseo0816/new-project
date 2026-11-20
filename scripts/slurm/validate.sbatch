#!/bin/bash
# Harness validation (GPT-2, RoBERTa against published BLiMP numbers) and a first
# conditional-table run on LLaDA (sample of short pairs).
# Submit from the project root:  mkdir -p logs && sbatch scripts/slurm/validate.sbatch
# A failing step does not stop the later steps; each step prints its exit code.
#
#SBATCH --job-name=np-validate
#SBATCH --partition=a100,h100,h100-mn
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/validate-%j.log

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export HF_HOME="${HF_HOME:-/mnt/cepheid/cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
ENVS="$HOME/envs"

echo "host: $(hostname)  start: $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

step() {  # step <env> <command...>
    local env=$1; shift
    echo; echo "##### $*  (env: $env)  $(date +%T)"
    "$ENVS/$env/bin/python" "$@" 2>&1 | grep -vE 'Warning|warnings.warn'
    echo "##### exit code: ${PIPESTATUS[0]}"
}

# GPT-2 medium (345M) is the GPT-2 with a published BLiMP number. About 1.5 GB.
step dream scripts/download.py gpt2m
export HF_HUB_OFFLINE=1

step dream tests/test_table.py
step dream scripts/score_blimp.py ar gpt2m --append-eos --run-name ar_gpt2m_eos   # published setup
step dream scripts/score_blimp.py ar gpt2m                                        # our rule: no end token
step dream scripts/score_blimp.py ar gpt2
step dream scripts/score_blimp.py pll roberta --batch-size 2048
step llada scripts/score_blimp.py table llada --max-len 8 --sample 300 --start none,tokenizer_bos --run-name table_llada_sample300

echo; echo "done: $(date)"
