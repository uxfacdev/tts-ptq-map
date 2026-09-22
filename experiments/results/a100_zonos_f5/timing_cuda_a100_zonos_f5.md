# CUDA timing / energy campaign (NVIDIA A100-SXM4-40GB)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: f5_fp32_nfe32, f5_int8wo_nfe32, f5_int8wo_nfe32_compiled, f5_fp32_nfe32_compiled. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 45.55 W (after: 48.07 W, drift 6%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| zonos_fp | 3 | 0.8408 | 0.0191 | 25.25 | 6753.6 | 7990.3 | 92.195 |
| zonos_int8wo | 3 | 3.3487 | 0.0191 | 25.24 | 6287.6 | 17966.1 | 207.495 |
| csm_bf16_compiled | 3 | 1.44 | 0.0059 | 6.56 | 4955.6 | 2404.7 | 28.654 |
