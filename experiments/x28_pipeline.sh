#!/bin/bash
# X28 pipeline (run from the course-project folder on the server): wait for the weights, wait for a free GPU, compute the probability features of
# DeepSeek-R1-0528-Qwen3-8B on its own recorded outputs, then run the packaged evaluations. Resumable (the feature file is append-only).
# Safety: starts the GPU job only when GPU memory used stays below 4000 MiB for 3 consecutive checks one minute apart; gives up at the deadline.
set -u
DEADLINE=$(date -d "2026-11-01 21:30" +%s)
M=models/DeepSeek-R1-0528-Qwen3-8B
log() { echo "$(date +%H:%M:%S) $*"; }
source env.sh
source envs/decider/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

log "waiting for the weights"
while true; do
  s1=$(stat -c %s $M/model-00001-of-000002.safetensors 2>/dev/null || echo 0)
  s2=$(stat -c %s $M/model-00002-of-000002.safetensors 2>/dev/null || echo 0)
  if [ "$s1" = "8610202930" ] && [ "$s2" = "7771313866" ]; then break; fi
  if [ $(date +%s) -gt $DEADLINE ]; then log "deadline while waiting for weights"; exit 1; fi
  sleep 60
done
log "weights complete; sha256 of the shards:"
sha256sum $M/model-0000*.safetensors

ok=0
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "$used" -lt 4000 ]; then ok=$((ok+1)); else ok=0; fi
  if [ $ok -ge 3 ]; then break; fi
  if [ $(date +%s) -gt $DEADLINE ]; then log "deadline while waiting for a free GPU (last used $used MiB)"; exit 2; fi
  sleep 60
done
log "GPU free; starting feature extraction"
TS=$(date +%Y%m%d_%H%M%S)
FEAT=runs/lrb/logprob_ds8b_$TS.jsonl
python experiments/lrb_logprob.py --model $M --inp data/lrb_DeepSeek-R1-0528-Qwen3-8B_outputs.jsonl --out $FEAT
rc=$?
log "feature extraction exit code $rc; rows: $(wc -l < $FEAT)"
if [ "$(wc -l < $FEAT)" -lt 2400 ]; then log "incomplete feature file; stop (rerun the same command with --out $FEAT to resume)"; exit 3; fi

CFG=configs/lrb_ds8b_gpt5_$TS.toml
cat > $CFG <<EOF2
compact = "data/llmrouterbench_compact.jsonl"
features = "$FEAT"
cheap = "DeepSeek-R1-0528-Qwen3-8B"
expensive = "gpt-5"
tolerances = [0.01, 0.02, 0.05]
seeds = [0, 1, 2, 3, 4]
EOF2
log "config $CFG"
nice -n 10 python -m routerkit.evaluate --config $CFG --out runs/lrb/x28_eval_$TS.md
nice -n 10 python -m routerkit.evaluate_ranked --config $CFG --out runs/lrb/x28_evalranked_$TS.md
nice -n 10 python -m routerkit.evaluate_guaranteed --config $CFG --seeds 0,1 --out runs/lrb/x28_evalguar_$TS.md
log "ALLDONE $TS"
