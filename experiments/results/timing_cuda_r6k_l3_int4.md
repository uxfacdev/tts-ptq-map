# CUDA timing / energy campaign (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition)

> **INCOMPLETE - DO NOT CITE.** GPU idle floor drifted during the campaign. Rerun on an idle GPU.

- 20 sentences x 5 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 3.32 W (after: 18.85 W, drift 468%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe8_compiled | 5 | 0.0091 | 0.0001 | 2.21 | 3708.8 | 457.3 | 3.593 |
| omnivoice_bf16_nfe8_compiled | 5 | 0.009 | 0.0009 | 2.2 | 3708.8 | 467.8 | 3.66 |
| omnivoice_int8dyn_lm_nfe8_compiled | 5 | 0.0101 | 0.0001 | 2.22 | 3560.8 | 562.6 | 4.415 |
| omnivoice_int4wo_lm_nfe8_compiled | 5 | 0.0195 | 0.0001 | 2.15 | 3590.8 | 1010.3 | 7.971 |
| orpheus_bf16 | 5 | 0.8991 | 0.0138 | 5.73 | 8586.8 | 25665.5 | 178.29 |
| orpheus_int8wo_compiled | 5 | 0.4561 | 0.0099 | 5.72 | 11830.8 | 15889.9 | 110.247 |
| orpheus_int4wo_compiled | 5 | 0.4471 | 0.0045 | 5.96 | 12896.8 | 11512.4 | 80.285 |
