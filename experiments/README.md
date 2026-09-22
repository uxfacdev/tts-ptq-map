# experiments/

## Output contract

A run is a directory `runs/<name>/` written by one runner call:

| file | content |
|---|---|
| `wav/<id>.wav` | one clip per sentence (not distributed; regenerated from fixed seeds) |
| `utts.jsonl` | per-utterance text, duration, generation time |
| `meta.json` | model, quantization settings, device, seed base, RTF, peak RSS |
| `quant_report.json` | the modules quantized, their parameters, the scheme |
| `eval_utts_lv3.jsonl` | per-utterance UTMOS, WER, CER, speaker similarity, MCD (`eval/measure.py`, whisper large-v3) |
| `eval_summary_lv3.json` | the means |
| `ci_lv3.json` | paired bootstrap intervals against the reference run (`results/bootstrap_ci.py`) |

Run names: `<model>_<lang>_<quant>_<scope>[_g128|_ptensor][_nfe<n>][_<platform>]`. Platform tags: `_cuda` (GPU), `_r6k` (x86 host with the RTX PRO 6000), none (Apple Silicon CPU or MPS). Seed replicates carry `_sb<seed base>`.

## The core comparisons

- Whole-model W8 / W6 / W4 at per-tensor, per-channel and group:128 scales, each against the model's own fp run at the same number of steps.
- One component at a time at W4, and everything except it.
- Mixed precision: the sensitive component at W8, the rest at W4.
- Simulated 8-bit activations (dynamic, per-tensor or per-channel) on top of the weight recipes.
- Calibrated PTQ (activation-aware scaling, per-layer GPTQ) on one component, same coverage as its RTN row.
- Real kernels: ONNX Runtime dynamic int8 and MatMulNBits (Supertonic), PyTorch dynamic int8 (Kokoro), torchao int8 / int4 weight-only (GPU LMs).

## Timing

`eval/timing_campaign.py` runs a condition several times with pinned threads on a quiet machine (idle and thermal gates, contended repeats dropped) and reports median RTF, peak RSS and, with `--energy`, whole-chip energy above the idle baseline. `eval/timing_campaign_cuda.py` does the same on a GPU with NVML energy. Only tables from a complete campaign with passing controls are cited.

See `REPRODUCE.md` for environments and `results/RESULTS.md` for the tables.
