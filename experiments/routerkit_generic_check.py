"""R5 check: export the LLMRouterBench gpt-5 pair to the generic routerkit format, load it back, compare, and re-run the Q1 evaluation on the reloaded data.
See CARDS.md card R5. Usage (course-project folder): python experiments/routerkit_generic_check.py --config configs/lrb_gpt5.toml --data-out data/pair_gpt5_<TS>.jsonl --out runs/lrb/generic_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from routerkit.adapter_generic import export_pair_jsonl, load_generic_pair
from routerkit.config import Config
from routerkit.data import load_lrb_pair
from routerkit.evaluate import honest_eval
from routerkit.signals import PROB_FEATS

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--data-out", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out) or os.path.exists(a.data_out):
    sys.exit("exists")
t0 = time.time()
cfg = Config.load(a.config)
d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
export_pair_jsonl(d, a.data_out, cfg.cheap, cfg.expensive, PROB_FEATS)
e, head = load_generic_pair(a.data_out)
same = {f: bool(np.array_equal(getattr(d, f), getattr(e, f))) for f in ("tasks", "s_cheap", "s_exp", "c_cheap", "c_exp", "prompt_tokens", "cheap_tokens", "feats")}
res = honest_eval(e, cfg.tolerances, cfg.seeds, cfg.outer_folds, cfg.inner_folds)
L = ["# R5: generic-format round trip (LLMRouterBench gpt-5 pair)", f"{len(e)} queries; file {os.path.basename(a.data_out)}; arrays identical after reload: {same}", "",
     "| tol (pts) | realised shortfall (pts) | realised saving mean +- sd | Q1 reference |", "|---|---|---|---|"]
ref = {0.01: "9.4%", 0.02: "18.5%", 0.05: "35.0%"}
for t in cfg.tolerances:
    sv, sh = np.array(res[t]["saving"]), np.array(res[t]["shortfall_points"])
    L.append(f"| {t * 100:.0f} | {sh.mean():+.2f} | {sv.mean():.1%} +- {sv.std():.1%} | {ref.get(t, '')} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
