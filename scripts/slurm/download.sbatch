#!/bin/bash
# T2 + T3 of test_plan_2026-11-17.md on a compute node (no downloads on the login node).
# CPU-only: builds the two Python envs with uv, then downloads the model checkpoints.
#
# Submit from the project root:
#   mkdir -p logs && sbatch scripts/slurm/download.sbatch                 # default list below
#   mkdir -p logs && sbatch scripts/slurm/download.sbatch dream llada     # only some items
# Re-submitting is safe: existing envs are reused and snapshot_download skips finished files.
#
#SBATCH --job-name=np-download
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/download-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

# Shared lab cache (already the login default). Qwen2.5-7B is already in it.
export HF_HOME="${HF_HOME:-/mnt/cepheid/cache/huggingface}"
ENVS="$HOME/envs"
echo "host: $(hostname)  HF_HOME: $HF_HOME  start: $(date)"

# T2: two envs, because Dream pins transformers 4.46.2 and LLaDA pins 4.38.2.
make_env() {
    local name=$1 tf=$2
    [ -x "$ENVS/$name/bin/python" ] || uv venv --seed --python 3.11 "$ENVS/$name"
    uv pip install --python "$ENVS/$name/bin/python" \
        torch==2.5.1 "transformers==$tf" huggingface_hub pandas pyarrow
    "$ENVS/$name/bin/python" -c \
        "import torch, transformers; print('$name env:', torch.__version__, transformers.__version__)"
}
make_env dream 4.46.2
make_env llada 4.38.2

# T3: downloads. blimp is left out of the default list: it is already in git under
# data/blimp, and re-downloading would add an untracked data/blimp/.cache folder.
if [ $# -eq 0 ]; then
    set -- gpt2 roberta qwen dream llada
fi
"$ENVS/dream/bin/python" scripts/download.py "$@"

echo "done: $(date)"
