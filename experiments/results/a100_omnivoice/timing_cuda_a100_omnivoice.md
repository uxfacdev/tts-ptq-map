# CUDA timing / energy campaign (NVIDIA A100-SXM4-40GB)

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 45.87 W (after: 47.24 W, drift 3%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe8 | 3 | 0.0618 | 0.0007 | 2.74 | 519.6 | 206.0 | 2.571 |
| omnivoice_bf16_nfe8 | 3 | 0.0577 | 0.0009 | 2.71 | 519.6 | 211.1 | 2.615 |
| omnivoice_bf16_nfe32 | 3 | 0.2163 | 0.0027 | 2.68 | 519.6 | 592.0 | 7.427 |
| omnivoice_int8dyn_lm_nfe32 | 3 | 2.318 | 0.0084 | 2.68 | 519.6 | 3178.3 | 39.854 |
| omnivoice_int8wo_lm_nfe32 | 3 | 0.2848 | 0.0008 | 2.7 | 519.6 | 740.1 | 9.315 |
| omnivoice_int8dyn_lm_nfe8 | 3 | 0.5778 | 0.0014 | 2.67 | 519.6 | 876.3 | 10.992 |
| omnivoice_fp16_nfe8_compiled | 3 | 0.0222 | 0.0002 | 2.72 | 519.6 | 228.4 | 2.853 |
| omnivoice_int8dyn_lm_nfe8_compiled | 3 | 0.0225 | 0.0001 | 2.69 | 519.6 | 188.9 | 2.353 |
| omnivoice_int8wo_lm_nfe8_compiled | 3 | 0.8344 | 0.0002 | 2.67 | 519.6 | 5841.9 | 72.924 |
