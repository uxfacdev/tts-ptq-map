# CUDA timing / energy campaign (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition)

> **INCOMPLETE - DO NOT CITE.** GPU idle floor drifted during the campaign. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 3.2 W (after: 13.94 W, drift 336%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe8 | 3 | 0.0408 | 0.0004 | 2.55 | 3708.8 | 738.4 | 9.216 |
| omnivoice_w4_nfe32 | 3 | 0.1353 | 0.0037 | 2.48 | 3700.8 | 1795.5 | 21.824 |
| omnivoice_bf16_nfe8 | 3 | 0.0413 | 0.0007 | 2.54 | 3708.8 | 762.0 | 9.504 |
| omnivoice_bf16_nfe32 | 3 | 0.1453 | 0.0042 | 2.52 | 3708.8 | 1844.1 | 23.258 |
| omnivoice_int8dyn_lm_nfe32 | 3 | 1.7245 | 0.1115 | 2.46 | 3432.8 | 10309.5 | 130.467 |
| omnivoice_int8wo_lm_nfe32 | 3 | 0.1886 | 0.0071 | 2.36 | 3434.8 | 2342.8 | 29.418 |
| omnivoice_int8dyn_lm_nfe8 | 3 | 0.4231 | 0.0039 | 2.47 | 3432.8 | 3145.6 | 39.027 |
| omnivoice_fp16_nfe8_compiled | 3 | 0.0179 | 0.001 | 2.49 | 3708.8 | 593.4 | 7.416 |
| omnivoice_int8dyn_lm_nfe8_compiled | 3 | 0.0202 | 0.0006 | 2.44 | 3560.8 | 772.7 | 9.701 |
| omnivoice_int8wo_lm_nfe8_compiled | 3 | 0.3085 | 0.0009 | 2.47 | 3562.8 | 5306.7 | 65.98 |
| orpheus_bf16 | 3 | 1.7507 | 0.0688 | 8.36 | 8586.8 | 20822.7 | 238.068 |
| orpheus_int8wo | 3 | 2.576 | 0.1597 | 8.46 | 11776.8 | 40843.3 | 465.149 |
| orpheus_int8wo_compiled | 3 | 0.7937 | 0.1594 | 8.74 | 11830.8 | 12012.6 | 137.476 |
| orpheus_bf16_compiled | 3 | 0.8294 | 0.0064 | 8.4 | 8804.8 | 15760.2 | 184.689 |
| kyutai_fp | 3 | 0.2846 | 0.0005 | 5.23 | 5686.8 | 3663.5 | 39.614 |
| kyutai_fp_nograph | 3 | 2.4598 | 0.2947 | 5.23 | 5578.8 | 16302.9 | 176.285 |
| kyutai_int8wo | 3 | 3.5275 | 0.267 | 5.18 | 5768.8 | 22623.6 | 250.705 |
| zonos_fp | 3 | 0.5979 | 0.0651 | 16.35 | 7210.8 | 10838.7 | 125.227 |
| zonos_int8wo | 3 | 1.6478 | 0.0052 | 16.04 | 6254.8 | 23812.9 | 275.567 |
| csm_bf16 | 3 | 2.1003 | 0.1947 | 7.83 | 5104.8 | 13990.1 | 173.145 |
| csm_int8wo | 3 | 2.9304 | 0.1781 | 7.92 | 5098.8 | 19895.9 | 246.97 |
| csm_int8wo_compiled | 3 | 1.1996 | 0.0641 | 7.87 | 5156.8 | 8472.3 | 102.323 |
| csm_bf16_compiled | 3 | 1.2385 | 0.0517 | 7.78 | 5254.8 | 9217.0 | 111.856 |
