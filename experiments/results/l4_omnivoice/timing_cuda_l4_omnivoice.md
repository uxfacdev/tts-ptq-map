# CUDA timing / energy campaign (NVIDIA L4)

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 17.13 W (after: 20.26 W, drift 18%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe8 | 3 | 0.0615 | 0.0008 | 2.81 | 470.9 | 299.3 | 3.738 |
| omnivoice_bf16_nfe8 | 3 | 0.0604 | 0.0006 | 2.73 | 470.9 | 301.5 | 3.753 |
| omnivoice_bf16_nfe32 | 3 | 0.2185 | 0.0024 | 2.91 | 470.9 | 926.0 | 11.524 |
| omnivoice_int8dyn_lm_nfe32 | 3 | 2.2056 | 0.0054 | 2.74 | 470.9 | 5487.8 | 68.795 |
| omnivoice_int8wo_lm_nfe32 | 3 | 0.2941 | 0.0068 | 2.79 | 470.9 | 1260.5 | 15.682 |
| omnivoice_int8dyn_lm_nfe8 | 3 | 0.5562 | 0.0032 | 2.74 | 470.9 | 1530.7 | 19.196 |
| omnivoice_fp16_nfe8_compiled | 3 | 0.0231 | 0.0001 | 2.77 | 470.9 | 290.1 | 3.604 |
| omnivoice_int8dyn_lm_nfe8_compiled | 3 | 0.024 | 0.0002 | 2.75 | 470.9 | 354.6 | 4.436 |
| omnivoice_int8wo_lm_nfe8_compiled | 3 | 1.0623 | 0.0001 | 2.76 | 470.9 | 4094.6 | 51.356 |
