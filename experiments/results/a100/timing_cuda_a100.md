# CUDA timing / energy campaign (NVIDIA A100-SXM4-40GB)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: omnivoice_fp16_nfe8, omnivoice_bf16_nfe8, omnivoice_bf16_nfe32, omnivoice_int8dyn_lm_nfe32, omnivoice_int8wo_lm_nfe32, omnivoice_int8dyn_lm_nfe8, omnivoice_fp16_nfe8_compiled, omnivoice_int8dyn_lm_nfe8_compiled, omnivoice_int8wo_lm_nfe8_compiled, kyutai_int8dyn, zonos_fp, zonos_int8wo, f5_fp32_nfe32, f5_int8wo_nfe32, f5_int8wo_nfe32_compiled, f5_fp32_nfe32_compiled. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 47.7 W (after: 49.51 W, drift 4%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| orpheus_bf16 | 3 | 2.7997 | 0.0245 | 10.18 | 519.6 | 7377.5 | 85.177 |
| orpheus_int8wo | 3 | 4.2968 | 0.06 | 9.97 | 519.6 | 36429.0 | 416.489 |
| orpheus_int8wo_compiled | 3 | 1.0324 | 0.0404 | 10.25 | 519.6 | 9609.5 | 108.383 |
| orpheus_bf16_compiled | 3 | 1.1769 | 0.0057 | 10.13 | 519.6 | 11890.3 | 132.831 |
| kyutai_fp | 3 | 0.4138 | 0.0003 | 5.27 | 519.6 | 2575.6 | 27.261 |
| kyutai_int8wo | 3 | 0.5185 | 0.0004 | 5.25 | 519.6 | 3623.0 | 38.51 |
| csm_bf16 | 3 | 2.9556 | 0.0179 | 6.09 | 519.6 | 3011.4 | 36.335 |
| csm_int8wo | 3 | 3.9919 | 0.0395 | 5.89 | 519.6 | 5404.6 | 65.718 |
| csm_int8wo_compiled | 3 | 1.3377 | 0.0216 | 5.99 | 519.6 | 2293.0 | 28.03 |
