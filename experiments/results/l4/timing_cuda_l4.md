# CUDA timing / energy campaign (NVIDIA L4)

> **INCOMPLETE - DO NOT CITE.** GPU idle floor drifted during the campaign. Rerun on an idle GPU.

- 20 sentences x 5 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 17.69 W (after: 22.01 W, drift 24%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe8 | 5 | 0.0836 | 0.0034 | 2.99 | 470.9 | 436.4 | 3.442 |
| omnivoice_fp16_nfe32 | 5 | 0.2574 | 0.0017 | 2.99 | 470.9 | 1460.4 | 11.538 |
| omnivoice_w4_nfe32 | 5 | 0.2515 | 0.0025 | 2.99 | 470.9 | 1456.0 | 11.224 |
| omnivoice_int8dyn_lm_nfe32 | 5 | 2.1763 | 0.0074 | 2.99 | 470.9 | 8677.1 | 63.634 |
| omnivoice_int8wo_lm_nfe32 | 5 | 0.3076 | 0.0021 | 2.99 | 470.9 | 1761.2 | 12.916 |
| omnivoice_int8dyn_lm_nfe8 | 5 | 0.5648 | 0.0068 | 3.0 | 470.9 | 2328.8 | 17.078 |
| omnivoice_fp16_nfe8_compiled | 5 | 0.4514 | 0.2533 | 2.97 | 470.9 | 1257.9 | 9.89 |
| omnivoice_int8dyn_lm_nfe8_compiled | 5 | 1.1262 | 0.894 | 2.99 | 470.9 | 2753.6 | 21.692 |
| omnivoice_int8wo_lm_nfe8_compiled | 5 | 0.5351 | 0.3673 | 3.01 | 470.9 | 1573.0 | 11.536 |
