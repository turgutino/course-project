# Practical feasibility notes (checked 2026-10-14)

## Our machine (read-only check with PowerShell)
- GPU: NVIDIA GeForce RTX 3060 Laptop, 6,144 MiB VRAM (driver 610.62); Intel UHD iGPU.
- RAM 15.7 GB; CPU Intel Core i7-12700H; free disk on E: 74.3 GB.
- Python 3.13.5, pip 26.1.1; WSL2 with Ubuntu is installed (default distro Ubuntu, version 2).
- Not checked: whether CUDA toolkit/PyTorch are installed; whether nvcc exists inside WSL.

## Strands Decider requirements (pyproject.toml, raw GitHub, read)
- Apache-2.0; Python >= 3.10; torch >= 2.7; transformers >= 5.15 and < 6; peft >= 0.21; accelerate; huggingface_hub >= 1.5; fastapi + uvicorn (server); pydantic; typer.
- Extras: `cuda` pulls flash-linear-attention (Triton kernels for the Gated DeltaNet layers) ONLY on Linux (sys_platform == 'linux'); causal-conv1d must be compiled against a local CUDA toolkit (not listed). `cpu`/`mps` need nothing extra. Docs say the authors train/serve from WSL2 for newer versions.
- Memory (from their docs): 2B model weights about 3.5 GiB bf16; peak about 5.4 GB on MPS for inference; training 12.4 GiB peak on an RTX 3090 (24 GiB). So inference on a 6 GB laptop GPU is plausible for short inputs but tight; CPU inference is slow (their M3 Pro CPU numbers: about 3.3 s for 256-token state, 5.4 s for 1,024 tokens; our i7-12700H likely similar order). Larger Gemma-4 variants (E4B about 15 GB, 12B about 23 GB) do NOT fit our GPU. Fine-tuning Decider is out of reach locally (needs about 24 GiB), but inference and LoRA on tiny models might be possible.
- Verified in docs/inference.md: the Qwen3.5-2B-Base weights are downloaded from Hugging Face on first load (about 4.5 GB); the Gemma-4 Decider memory table (bf16 GPU / fp32 CPU): E2B about 9 / 19 GB, E4B about 15 / 30 GB, 12B about 23 / 46 GB, 26B-A4B about 51 / 101 GB (activations extra). So even the smallest Gemma-4 Decider (E2B) exceeds our 6 GB GPU, and on CPU (fp32) the Qwen3.5-2B model needs roughly 8 GB RAM by my arithmetic (2B parameters x 4 bytes; not stated in the docs).
- Frozen baselines such as Qwen3.5-4B in bf16 (about 8 GB) do not fit 6 GB VRAM; would need 4-bit quantization or a smaller model, or an API/cloud GPU.
- Implication: plan experiments around (a) Decider 2B inference locally in WSL2 or CPU on a modest number of queries; (b) heavy parts (large frozen LLMs, GEPA reflection model, generating per-model outcomes) via APIs or borrowed GPU time. Ask the supervisor whether per-model outcomes will be PRECOMPUTED in the dataset (strongly preferred).

## Data resources for prototyping before the supervisor's dataset
- RouterBench (HF withmartian/routerbench): 11 LLMs, 30K+ prompts, 405K+ outcomes; files routerbench_0shot.pkl, routerbench_5shot.pkl, routerbench_raw.pkl; HF card shows no license field in metadata; the GitHub code repo withmartian/routerbench is MIT. The data are PICKLE files: do not unpickle untrusted files (arbitrary code execution); verify provenance (official org) and load in a sandbox/venv or with a restricted unpickler. Not downloaded.
- LLMRouterBench (GitHub ynulihao/LLMRouterBench; HF dataset NPULH/LLMRouterBench, file bench-release.tar.gz plus download.md, license field empty in HF metadata; README badge says MIT while the GitHub API reported none): 400K+ instances, 21 datasets, 33 models. Data are standardized JSON records under results/bench/<dataset>/ with fields origin_query, prompt, prediction (raw output), ground_truth, score, prompt_tokens, completion_tokens, cost (README). Performance setting: 15 datasets (AIME 60, MATH500 500, MATHBench 150, HumanEval 164, MBPP 974, LiveCodeBench 1055, BBH 1080, KORBench 1250, Knights&Knaves 700, MMLU-Pro 1000, GPQA 198, FinQA 1147, MedQA 1273, EmoryNLP 697, MELD 1232) with 20 lightweight (~7B) models; Performance-Cost setting: 10 datasets with 13 flagship models (some scored by LLM judge: HLE, SimpleQA, ArenaHard). JSON (not pickle) is the safer format. Tarball size unknown (not downloaded).
- xRouteBench (HF ulab-ai/xRouteBench): 4,767 instances; license not checked.
- LLMRouter (ulab-uiuc) is MIT per its README badge; GitHub API call returned no data (rate limit or error), so not independently confirmed.
- gepa-ai/gepa is MIT per its README badge (API check failed the same way).

## Free/cheap model access mentioned in sources
- LLMRouter README says NVIDIA endpoints (build.nvidia.com) offer free API keys; usage limits unknown; not verified by me. Local servers (Ollama, vLLM, SGLang) supported through OpenAI-compatible endpoints.

## CPU int8 serving evidence for Decider (AWS Builder Center post on AgentCore, read via WebFetch digest, 2026-10-14)
- Setup: 2 vCPU Arm Neoverse N1, 8.2 GB RAM microVM. Method: load bf16, merge LoRA, PyTorch dynamic int8 quantization of all 186 linear layers (qnnpack engine; onednn spiked memory on long prompts), keep token embedding in bf16, re-store tensors to drop copy-on-write pages. Memory: int8 peak while loading 6.55 GB, resident when ready 4.24 GB (weights 2.41 GB); fp32 CPU load about 9.0 GB (estimate). Downloads: 4.6 GB of weights per fresh session. Cold start about 70 s.
- Latency on that weak CPU: 7.6 s for 1 yes/no question with a 94-token prompt; 20-23 s for 3 questions with a 248-token prompt; 76% of a forward pass in int8 linear layers (compute-bound on two cores). Throughput: 6.3 decisions/min with 1 warm session, 11.4/min with 4 sessions.
- Accuracy parity: int8 vs bf16 gave the same decision on 28 of 30 questions (largest probability change 0.201); int8 local vs int8 AgentCore 30/30. => int8 changes probabilities noticeably: calibration must be measured on the exact serving configuration we use.
- Implication for our i7-12700H with 15.7 GB RAM: CPU int8 or fp32 inference should fit in memory (about 4.2 GB int8; the docs' fp32 path about 8-9 GB) and likely be faster than the 2-vCPU Arm figures, but I have NOT measured it. The sample repo is Vivek0712/strands-decider-agentcore (MIT-0).
