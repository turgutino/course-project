#!/bin/bash
# X28 pipeline v2 (run from the course-project folder on the server): like x28_pipeline.sh, but the GPU is shared with a neighbour whose memory use comes and goes,
# so the feature extraction is retried: wait for a free GPU (memory used below 4000 MiB in 3 consecutive checks 20 s apart), run lrb_logprob.py (resumable,
# append-only; it refuses to start on a busy GPU), and if it ends before all records are done, wait again and resume with the same output file.
# After the features are complete the packaged evaluations run. Gives up at the deadline.
set -u
DEADLINE=$(date -d "2026-11-01 22:30" +%s)
M=models/DeepSeek-R1-0528-Qwen3-8B
log() { echo "$(date +%H:%M:%S) $*"; }
source env.sh
source envs/decider/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
TS=$(date +%Y%m%d_%H%M%S)
FEAT=runs/lrb/logprob_ds8b_$TS.jsonl
log "pipeline v2 start; feature file $FEAT"

n_done() { if [ -f "$FEAT" ]; then wc -l < "$FEAT"; else echo 0; fi; }

fails=0
while [ "$(n_done)" -lt 2435 ]; do
  prev=$(n_done)
  ok=0
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -lt 4000 ]; then ok=$((ok+1)); else ok=0; fi
    if [ $ok -ge 3 ]; then break; fi
    if [ $(date +%s) -gt $DEADLINE ]; then log "deadline while waiting for a free GPU (done $(n_done) of 2435)"; exit 2; fi
    sleep 20
  done
  log "GPU free; extraction (done so far: $(n_done) of 2435)"
  python experiments/lrb_logprob.py --model $M --inp data/lrb_DeepSeek-R1-0528-Qwen3-8B_outputs.jsonl --out $FEAT
  rc=$?
  log "extraction ended with exit code $rc; done $(n_done) of 2435"
  if [ "$(n_done)" -le "$prev" ]; then fails=$((fails+1)); else fails=0; fi
  if [ $fails -ge 4 ]; then log "no progress in 4 consecutive attempts; stop"; exit 4; fi
  if [ $(date +%s) -gt $DEADLINE ]; then log "deadline reached"; exit 3; fi
  sleep 30
done

CFG=configs/lrb_ds8b_gpt5_$TS.toml
cat > $CFG <<EOF2
compact = "data/llmrouterbench_compact.jsonl"
features = "$FEAT"
cheap = "DeepSeek-R1-0528-Qwen3-8B"
expensive = "gpt-5"
tolerances = [0.01, 0.02, 0.05]
seeds = [0, 1, 2, 3, 4]
EOF2
log "features complete; config $CFG"
nice -n 10 python -m routerkit.evaluate --config $CFG --out runs/lrb/x28_eval_$TS.md
nice -n 10 python -m routerkit.evaluate_ranked --config $CFG --out runs/lrb/x28_evalranked_$TS.md
nice -n 10 python -m routerkit.evaluate_guaranteed --config $CFG --seeds 0,1 --out runs/lrb/x28_evalguar_$TS.md
log "ALLDONE $TS"
