# Reproducing the runs

## Environments

| models | environment |
|---|---|
| Supertonic V3 (ONNX Runtime), Kokoro, MMS-TTS, StyleTTS 2 | `pip install -r requirements.txt` (macOS on Apple Silicon or Linux x86) |
| OmniVoice, F5-TTS, Zonos, Dia, Orpheus, Kyutai TTS, CSM-1B, Chatterbox, VoxCPM | a CUDA machine: `pip install -r requirements-cuda.txt`, or the image in `gpu/Dockerfile`; `gpu/pip_freeze_cuda.txt` is the exact environment of the GPU runs |
| F5-TTS | its own package version is pinned in the runner header |

Some checkpoints are gated on the Hugging Face Hub (CSM-1B, Orpheus): accept their terms and set `HF_TOKEN`.

## A run from its name

Each row of `results/grid_lv3.csv` names a run. The columns `model`, `lang`, `quant`, `scheme`, `scope` and `nfe` are the runner options; for example `supertonic_en_w4sim_novoc_g128_nfe8_r6k` is

```bash
python runners/run_supertonic.py --sentences data/sentences_en.txt --lang en --steps 8 \
    --quant w4sim --scheme group:128 --components text_encoder,duration_predictor,vector_estimator \
    --outdir runs/supertonic_en_w4sim_novoc_g128_nfe8_r6k
```

and `kyutai_en_w4_depformer_gptq_g128` is

```bash
python runners/run_kyutai.py --sentences data/sentences_en.txt --device cuda \
    --quant w4 --scope depformer --scheme group:128 --calib-method gptq \
    --outdir runs/kyutai_en_w4_depformer_gptq_g128
```

`meta.json` of every distributed run records the full configuration, so the options can also be read from there.

## Scoring

```bash
python eval/measure.py --rundir runs/<run> --ref-rundir runs/<fp run> --asr-model large-v3 --suffix _lv3
python results/bootstrap_ci.py --runs runs --out results --suffix _lv3
python eval/second_proxies.py --suffix _lv3        # NISQA-TTS and DNSMOS (NISQA repository and weights required)
```

Seeds are fixed per utterance (a per-model base plus the sentence index), so two runs of the same command produce the same clips on the same hardware and software; across hardware, sampling models differ by the amounts in `results/seed_variance_lv3.md`.

## Timing on a Mac

```bash
python eval/timing_campaign.py --only supertonic_fp32_nfe8,supertonic_dyn8_novoc_nfe8 --wait-quiet 3600
python eval/timing_campaign.py --energy ...      # whole-chip energy via powermetrics (needs sudo)
```

The campaign refuses to measure on a busy machine and drops contended repeats.
