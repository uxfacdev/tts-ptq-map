# CUDA timing / energy campaign (NVIDIA L4)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: f5_fp32_nfe32, f5_int8wo_nfe32, f5_int8wo_nfe32_compiled, f5_fp32_nfe32_compiled. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 16.44 W (after: 20.9 W, drift 27%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| zonos_fp | 3 | 1.6142 | 0.0051 | 36.97 | 6848.9 | 8263.3 | 95.614 |
| zonos_int8wo | 3 | 2.8933 | 0.0005 | 25.27 | 5940.9 | 14406.1 | 166.443 |
| csm_bf16_compiled | 3 | 1.4192 | 0.0088 | 6.24 | 4422.9 | 4773.0 | 58.781 |
