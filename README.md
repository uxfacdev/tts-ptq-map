# tts-ptq-map

Code, evaluation sentences, per-utterance scores and timing records for the paper

> **Same Bit Width, Different Outcomes: Post-Training Quantization of Text-to-Speech Across Architectures** (submitted to ICASSP 2027; preprint arXiv:2609.28974, https://arxiv.org/abs/2609.28974)

The study applies post-training quantization (PTQ) to thirteen open text-to-speech systems under one protocol and compares every quantized condition with the same model's own full-precision baseline at matched sampling steps: weight-only round-to-nearest at 8, 6 and 4 bits with per-tensor, per-channel and group-wise scales, component ablations, mixed-precision recipes, simulated 8-bit activations, GPTQ and activation-aware calibration, real int8 and int4 kernels on CPU (ONNX Runtime, PyTorch) and GPU (torchao), and a staged evaluation procedure applied blind to two held-out models.

## Quickstart

```bash
git clone https://github.com/uxfacdev/tts-ptq-map.git
cd tts-ptq-map/experiments
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # CPU / Apple Silicon; requirements-cuda.txt for a CUDA machine

# 1. synthesize one condition (weights download from their public sources on first use)
python runners/run_kokoro.py --sentences data/sentences_en.txt --quant w4 --scheme per_channel --outdir runs/kokoro_en_w4_all
python runners/run_kokoro.py --sentences data/sentences_en.txt --quant none --outdir runs/kokoro_en_fp32_all

# 2. score it against its own full-precision run (UTMOS, whisper large-v3 WER/CER, similarity, MCD)
python eval/measure.py --rundir runs/kokoro_en_w4_all --ref-rundir runs/kokoro_en_fp32_all --asr-model large-v3 --suffix _lv3

# 3. paired bootstrap intervals for every run under runs/
python results/bootstrap_ci.py --runs runs --out results --suffix _lv3
```

Every runner takes the same options: `--quant none|w8|w6|w4|mixed` (`--mixed-spec scope=bits,...`), `--scheme per_tensor|per_channel|group:128`, `--scope <component>`, `--act-scheme per_tensor|per_channel` for simulated 8-bit activations, `--torchao int8wo|int8dyn|int4wo` for real kernels, and `--calib-method smooth|gptq` where calibration applies. `python runners/run_<model>.py --help` lists the scopes of that model.

## How to use the repository

- **Look up a number from the paper.** `experiments/results/RESULTS.md` maps every number in the paper to its run directory and indexes the tables; `grid_lv3.csv` has one row per run and `ci_lv3.csv` the paired intervals. The run name in a row is a directory under `experiments/runs/` with the configuration (`meta.json`), what was quantized (`quant_report.json`), the per-utterance scores (`eval_utts_lv3.jsonl`) and the interval file (`ci_lv3.json`).
- **Reproduce a run.** `experiments/REPRODUCE.md` gives the environment per model class and the exact command for any run name.
- **Time a condition.** `eval/timing_campaign.py` (CPU, pinned threads, quiet-machine gates, optional energy) and `eval/timing_campaign_cuda.py` (GPU, NVML energy).
- **Run the listening test.** `analysis/make_listening_test.py` builds a self-contained HTML page from synthesized runs; `analysis/listening_test_v2_analyze.py` scores the returned JSON files.

## Layout

| Path | Content |
|---|---|
| `experiments/MODELS_AND_SETTINGS.md` | Summary tables of the evaluated models, the separately quantized components, the quantization settings, and the measurements |
| `experiments/data/` | 200 English and 200 Korean FLORES-200 devtest sentences (seed 20260815; `build_sentences.py` regenerates them), 64 + 64 FLORES dev calibration sentences |
| `experiments/runners/` | One runner per model: Supertonic V3, OmniVoice, Kokoro, F5-TTS, StyleTTS 2, MMS-TTS, Zonos, Dia, Orpheus, Kyutai TTS, CSM-1B, Chatterbox, VoxCPM |
| `experiments/lib/` | Weight-only RTN for PyTorch and ONNX, simulated activation quantization, activation-aware scaling, per-layer GPTQ, torchao and ONNX Runtime 4-bit helpers |
| `experiments/eval/` | Quality scoring, second naturalness proxies (NISQA-TTS, DNSMOS), timing and energy campaigns, ONNX Runtime profiling |
| `experiments/gpu/` | GPTQ / activation-aware calibration of OmniVoice, the Docker image, the pinned CUDA environment |
| `experiments/analysis/` | Storage of the recipes, weight and activation statistics, the listening test |
| `experiments/results/` | Aggregated tables and timing records (see `RESULTS.md`) |
| `experiments/runs/<run>/` | Per-run records of the paper-grade evaluation pass (audio is not included; runs regenerate from fixed per-utterance seeds) |

Hardware used in the paper: a Mac mini M4 Pro for on-device timing and energy, an x86 host with an NVIDIA RTX PRO 6000 for GPU quality runs and calibration, and A100 / L4 GPUs for the GPU timing contrast.

## Data and licenses

Evaluation text: FLORES-200 (CC BY-SA 4.0). Model checkpoints keep their own licenses (named in each runner's header). NISQA-TTS weights are CC BY-NC-SA 4.0 (research use). Code in this repository: MIT License (`LICENSE`).
