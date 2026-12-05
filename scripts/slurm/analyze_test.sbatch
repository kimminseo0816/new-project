#!/bin/bash
# Held-out analysis for both models. CPU only.
# Submit from the project root:  sbatch scripts/slurm/analyze_test.sbatch
# One model only:                sbatch --export=ALL,MODELS=dream scripts/slurm/analyze_test.sbatch
# On the held-out pairs the whole job took 47 minutes (job 446629); the table analysis (analyze_dev.py) is the slow step.
#
#SBATCH --job-name=np-analyze-test
#SBATCH --partition=a100,h100,h100-mn
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/analyze-test-%j.log

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PYTHONDONTWRITEBYTECODE=1
PY="$HOME/envs/dream/bin/python"
step() { echo; echo "##### $*"; "$PY" "$@" > /dev/null; echo "##### exit code: $?   $(date)"; }
for m in ${MODELS:-llada dream}; do
    step scripts/analyze_long.py $m direct_${m}_test__start-eos__end-eos direct_${m}_test_fp32conf__start-eos__end-eos table_${m}_test__start-eos__end-eos none
    step scripts/analyze_dev.py table_${m}_test start-eos__end-eos
    step scripts/analyze_plan1201.py $m test
    step scripts/analyze_recommend.py $m test
done
echo "done: $(date)"
