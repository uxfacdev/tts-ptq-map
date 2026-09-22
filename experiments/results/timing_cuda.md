# CUDA timing / energy campaign (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition)

> **INCOMPLETE - DO NOT CITE.** GPU idle floor drifted during the campaign. Rerun on an idle GPU.

- 20 sentences x 5 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 5.66 W (after: 11.47 W, drift 103%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe4 | 5 | 0.0342 | 0.0026 | 2.04 | 638.6 | 644.6 | 5.096 |
| omnivoice_fp16_nfe8 | 5 | 0.0491 | 0.0006 | 2.1 | 638.6 | 872.6 | 6.879 |
| omnivoice_fp16_nfe16 | 5 | 0.0809 | 0.0022 | 2.02 | 638.6 | 1358.7 | 10.683 |
| omnivoice_fp16_nfe32 | 5 | 0.141 | 0.0177 | 2.04 | 638.6 | 2270.8 | 17.965 |
| omnivoice_w4_nfe32 | 5 | 0.1383 | 0.0064 | 2.02 | 638.6 | 2354.4 | 17.963 |
| omnivoice_w4g128_nfe32 | 5 | 0.1391 | 0.0052 | 2.12 | 638.6 | 2394.3 | 18.43 |
| omnivoice_mixed_lm4head8_nfe32 | 5 | 0.1405 | 0.0201 | 1.95 | 638.6 | 2373.9 | 18.722 |
