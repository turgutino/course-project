# How to reproduce every result (written 2026-10-24)

Principle: every script is create-only (it refuses to overwrite its output) and every experiment has a card in experiments/CARDS.md with its question and decision rule. Output names carry a timestamp; the files copied into runs_lrb/ and runs_e0/ are the ones quoted in the report.

## 0. Environments
- Local PC (Windows, Python 3.13.5): numpy, scipy, scikit-learn, pandas, matplotlib, PyMuPDF. Used for light data preparation, plots and writing. Run with `python -I script.py` (isolated mode).
- AutoDL server (key login, shared): folder /root/autodl-tmp/turgutino/projects/course-project; envs/decider (Python 3.13, torch 2.14.1+cu126, transformers 5.19.0, strands-decider, scikit-learn 1.9.1, numpy 2.5), envs/startlux (transformers 5.8.1, flash-linear-attention 0.5.2, causal-conv1d 1.7.0). `source env.sh` sets HF_ENDPOINT=https://hf-mirror.com, caches and PYTHONDONTWRITEBYTECODE. Rules: no deletions, no overwrites, GPU only when free (scripts check).
- Server scripts live in experiments/ next to this file; data in data/; outputs in runs/lrb/ and runs/e0/; logs in logs/.

## 1. Data
1. LLMRouterBench archive: https://huggingface.co/datasets/NPULH/LLMRouterBench (bench-release.tar.gz, 1,283,503,080 bytes, sha256 b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1; MIT per the code repository README). Extract with Python tarfile and filter="data" into data/llmrouterbench/.
2. `python -I experiments/lrb_compact.py` -> data/llmrouterbench_compact.jsonl (548,059 rows; dataset, split, model, index, score, cost, tokens).
3. `python -I experiments/lrb_queries.py` -> data/llmrouterbench_queries.jsonl (prompt text per dataset/split/index; 76,703 rows).
4. `python -I experiments/lrb_extract_outputs.py --model Qwen3-8B` -> data/lrb_Qwen3-8B_outputs.jsonl (prompt, raw output, score for the five datasets, 2,435 rows).
5. Alignment check: `python -I experiments/lrb_align_check.py --out runs_lrb/align_check_<date>.md` (index is a perfect alignment key for all 30 dataset/splits).
6. Copy data/llmrouterbench_compact.jsonl, data/llmrouterbench_queries.jsonl and data/lrb_Qwen3-8B_outputs.jsonl to the server data/ folder (scp, new files).

## 1b. Second benchmark: RouterEval (added 2026-11-01)
router_dataset.zip from https://huggingface.co/datasets/linggm/RouterEval (267,235,441 bytes, sha256 cb17dda3ca346a2d4eb429b5afd33359c343e2b4bb33ed14611211332ad802e7), downloaded with curl through the mirror into data/routereval_20261101/ (new folder); members are extracted one by one into data/routereval_20261101/extracted/. The pickles are untrusted: open them only with experiments/inspect_pickle.py (restricted unpickler, python -I).

Also downloaded 2026-11-01: leaderboard_score.zip (83,796,200 bytes, sha256 21e0429f549898afdf229dac9d7f77c49b5ff8061340d8b86ed6031a38a54077) into the same folder; leaderboard_new.pkl and leaderboard_mmlu_pro.pkl extracted; experiments/routereval_x26.py reads leaderboard_new.pkl through the restricted unpickler (python -I).

## 2. Models on the server (all inside models/)
- Qwen/Qwen3-8B (16.4 GB, plain HTTP, Xet disabled, parallel files, about 20 minutes through hf-mirror.com).
- Qwen/Qwen3-Embedding-0.6B (1.2 GB; first attempt needs HF_HUB_DISABLE_XET=1).
- StartLux-Decision-2B is read from a shared folder (read-only); the Strands Decider checkpoint downloads into hf_cache.

## 3. Signals (server)
- Embeddings: `python experiments/lrb_embed2.py --model models/Qwen3-Embedding-0.6B --name emb_qwen3_0.6b_<TS>` (about 5 minutes on the RTX 4090 D; resumable parts).
- Own token-probability features: `python experiments/lrb_logprob.py --model models/Qwen3-8B --inp data/lrb_Qwen3-8B_outputs.jsonl --out runs/lrb/logprob_qwen3-8b_<TS>.jsonl` (49 minutes, 2,435 records, 16k-token cap).
- Hidden-state features: `python experiments/lrb_hidden.py --model models/Qwen3-8B --inp data/lrb_Qwen3-8B_outputs.jsonl --name hidden_qwen3-8b_<TS>` (44 minutes).
The experiments below refer to runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl and runs/lrb/emb_qwen3_0.6b_20261024_142750 (+ .keys.jsonl).

## 4. Experiments (CPU unless noted; `--feat` = the logprob file, `--emb` = the embedding prefix)
| step (card) | script | key arguments | output in runs/lrb |
|---|---|---|---|
| E0 decision-model calibration (GPU) | e0_run.py, e0_analyze.py (earlier version e0_decider_calibration.py, Strands Decider only) | --model strands or startlux | runs_e0/ (STATUS, reports) |
| headroom, pairs, oracle bound | lrb_headroom.py, lrb_pairs.py, lrb_oracle_bound.py | none | headroom, pairs, oracle_bound |
| simple routers (TF-IDF and embedding kNN) | lrb_baselines.py, lrb_baselines2.py | --setting L or P (--emb) | baselines_* |
| free-signal cascade | lrb_cascade.py, lrb_cascade2.py | --cheap --expensive | cascade_* |
| own-probability cascade (E2) | lrb_cascade3.py | --feat --expensive | cascade3_* |
| honest operating point (Q1) | lrb_honest2.py (lrb_honest.py crashed: superseded) | --feat | honest_* |
| calibration and ablations (Q2, Q3) | lrb_q23.py | --feat | q23_* |
| embeddings added (Q4) | lrb_q4.py | --feat --emb | q4_* |
| curves (Q5) and plot | lrb_curves.py, plot_curves.py (local) | --feat | curves_*.csv/.png |
| cost-aware ranking (Q7, Q8) | lrb_q7b.py (lrb_q7.py crashed: superseded), lrb_q8.py | --feat | q7_*, q8_* |
| leave-one-dataset-out, few-shot (Q9, Q10) | lrb_q9.py, lrb_q10.py | --feat | q9_*, q10_* |
| pre-answer router, dataset-only ablation (X7, X8) | lrb_x7.py, lrb_x8.py | --feat --emb (--variant) | x7_*, x8_* |
| within-dataset value (X9) | lrb_x9.py | --feat | x9_* |
| price sensitivity (X5) | lrb_x5.py | --feat | x5_* |
| safety margin (X11) | lrb_x11.py | --feat | x11_* |
| bootstrap intervals (X12) | lrb_x12.py | --feat | x12_* |
| hidden-state probes (X13) | lrb_x13.py | --feat --hidden | x13_* |
| other expensive partners (X14) | lrb_x14.py | --feat | x14_* |
| risk control (X15, X15b, X16) | lrb_x15.py, lrb_x15b.py, lrb_x16.py | --feat | x15_*, x15b_*, x16_* |
| bound validity simulation (server CPU) | test_bounds.py | none (prints a table) | console output, recorded in CARDS.md |
| routerkit package check (P1) | routerkit_regress.py (+ tests_routerkit/run_plain.py) | --feat (no python -I) | regress_* |
| routerkit evaluation CLI (P2) | python -m routerkit.evaluate (run from the course-project folder; tests: tests_routerkit/run_plain2.py) | --config configs/lrb_gpt5.toml | eval_* |
| routerkit ranked evaluation (P3) | python -m routerkit.evaluate_ranked | --config configs/lrb_gpt5.toml --out | evalranked_* |
| routerkit guaranteed calibration (R1) | python -m routerkit.evaluate_guaranteed | --config configs/lrb_gpt5.toml --seeds 0,1 --out | evalguar_* |
| routerkit unit tests (P2, R2) | tests_routerkit/run_all3.py (older runners also execute superseded test files that fail by my own test errors) | none | console (all tests) |
| three-tier cascade (X4) | lrb_x4.py (uses routerkit; no python -I) | --config configs/lrb_gpt5.toml --out | x4_* |
| generic dataset format round trip (R5) | routerkit_generic_check.py | --config --data-out data/pair_<TS>.jsonl --out | generic_* |
| routerkit direct router (R7) | python -m routerkit.evaluate_direct | --config configs/lrb_gpt5.toml --emb runs/lrb/emb_qwen3_0.6b_20261024_142750 --out | evaldirect_* |
| accuracy-first regime (X18) | python -m routerkit.evaluate_ranked | --config configs/lrb_gpt5_acc.toml --out | x18_* |
| accuracy headroom and predictability (X19, X19b) | lrb_x19.py, lrb_x19b.py (use routerkit; no python -I) | --config configs/lrb_gpt5.toml --out | x19_*, x19b_* |
| valid selection rules (X20) | lrb_x20.py (uses routerkit.guarantee_fs; no python -I) | --config configs/lrb_gpt5.toml --seeds 0,1 --out | x20_* |
| selection coverage simulation (X21, X21b) | test_selection.py, test_selection2.py (use routerkit; no python -I) | --out | x21_*, x21b_* (x21 first version uninformative) |
| plug-in betting bound (X22, X22a, X22b) | test_bounds2.py, lrb_x22.py, lrb_x22b.py (use routerkit; no python -I) | --config configs/lrb_gpt5.toml --seeds 0,1 --out | x22a_*, x22_* (unpermuted: order problem), x22b_* |
| selection coverage with the plug-in bound (X21c) | test_selection3.py (uses routerkit; no python -I) | --out | x21c_* |
| E1 option-letter probe (early, not used in the final results) | e1_build_queries.py, e1_run.py | see the docstrings (ARC-Challenge + MMLU sample, one forward pass per query) | not part of the reported results |
| guaranteed vs plain thresholds at 1 / 2 / 5 points (X17, original script) | lrb_x17.py | --feat | x17_* (reproduced by routerkit.evaluate_guaranteed, R1) |
| transfer-informed betting pilot (X23c; X23 and X23b are void) | lrb_x23c.py (diag_x23.py explains the bug) | --config configs/lrb_gpt5.toml --out | x23c_* |
| reproducibility re-run of the packaged commands (W2) | experiments/w2_repro.sh | none (run from the course-project folder) | w2_* (identical to eval_ / evalranked_ / evalguar_ / evaldirect_ of 2026-10-30) |
| benefit-regression baseline (X24) | lrb_x24.py (uses routerkit; no python -I) | --config configs/lrb_gpt5.toml --out | x24_* |
| task-type lookup on RouterEval leaderboard scores (X26) | routereval_x26.py (restricted unpickler; python -I) | --pkl data/routereval_20261101/extracted/leaderboard_score/leaderboard_new.pkl --out | x26_* |
| dataset-only router over 20 cheap / expensive pairs (X27) | lrb_x27.py (uses routerkit) | --out | x27_* |
| free-signal cascade over 20 pairs (X29) | lrb_x29.py (uses routerkit) | --out | x29_* |
| free-signal AUROC for 5 cheap models (X30) | lrb_x30.py (uses routerkit.signals) | --out | x30_* |
| price of the guarantee over 10 pairs (X31) | lrb_x31.py (uses routerkit) | --out | x31_* |
| summary figure | plot_summary.py (local) | output path | runs_lrb/summary_savings.png |
Most analysis scripts import lrb_honest2.py (load_pair, PROB_FEATS), so keep it in the same folder. Typical call on the server: `cd <course-project>; source env.sh; source envs/decider/bin/activate; python experiments/lrb_x12.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/x12_<TS>.md`.

## 5. Known quirks and corrections (read before trusting a file)
- lrb_honest.py and lrb_q7.py crashed (column unpack, log of zero cost); the working versions are lrb_honest2.py and lrb_q7b.py.
- The first cascade table (cascade_20261022) has an 'oracle cascade' row that is NOT an upper bound; the correct bound is runs_lrb/oracle_bound_20261022_b.md.
- 9 gpt-5 records have cost 0 (failed calls); a floor of 1e-4 is used inside log-cost models only.
- Seeds, folds and bootstrap settings are inside each script and its card; results differ slightly between scripts that use different numbers of seeds.
- A tool quirk during authoring: doubled backslash-n inside Python written through a shell heredoc turned into real newlines (affects generated scripts); write such files with a file-writing tool.

## 6. What is not reproducible from this repository alone
Server model folders of other users (StartLux), the hf-mirror download speeds, and exact GPU timings; token probabilities are recomputed from recorded text (not the benchmark's sampling-time probabilities).

(Addendum 2026-11-01) Second cheap model: weights of deepseek-ai/DeepSeek-R1-0528-Qwen3-8B downloaded with curl through the mirror into models/DeepSeek-R1-0528-Qwen3-8B (shard sha256 values equal the LFS ids); its recorded outputs are extracted with experiments/lrb_extract_outputs.py --model DeepSeek-R1-0528-Qwen3-8B; experiments/x28_pipeline.sh computes the probability features when the GPU is free and runs the packaged evaluations.
