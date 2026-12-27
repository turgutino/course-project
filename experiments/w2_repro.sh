#!/bin/bash
# W2: re-run the four packaged evaluations with new output names (run from the course-project folder).
set -e
TS=$(date +%Y%m%d_%H%M%S)
source env.sh
source envs/decider/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
C=configs/lrb_gpt5.toml
nice -n 10 python -m routerkit.evaluate --config $C --out runs/lrb/w2_eval_$TS.md
nice -n 10 python -m routerkit.evaluate_ranked --config $C --out runs/lrb/w2_evalranked_$TS.md
nice -n 10 python -m routerkit.evaluate_guaranteed --config $C --seeds 0,1 --out runs/lrb/w2_evalguar_$TS.md
nice -n 10 python -m routerkit.evaluate_direct --config $C --emb runs/lrb/emb_qwen3_0.6b_20261024_142750 --out runs/lrb/w2_evaldirect_$TS.md
echo ALLDONE $TS
