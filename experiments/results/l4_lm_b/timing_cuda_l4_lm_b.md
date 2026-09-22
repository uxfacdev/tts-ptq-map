# CUDA timing / energy campaign (NVIDIA L4)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: kyutai_int8dyn, zonos_fp, zonos_int8wo, f5_fp32_nfe32, f5_int8wo_nfe32, f5_int8wo_nfe32_compiled, f5_fp32_nfe32_compiled. GPU idle floor drifted during the campaign. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 16.32 W (after: 20.66 W, drift 27%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| kyutai_fp | 3 | 0.5658 | 0.0015 | 5.27 | 470.9 | 2715.7 | 28.646 |
| kyutai_int8wo | 3 | 0.5607 | 0.0008 | 5.15 | 470.9 | 2778.1 | 28.511 |
| csm_bf16 | 3 | 3.1027 | 0.0273 | 6.66 | 470.9 | 7970.5 | 92.68 |
| csm_int8wo | 3 | 4.2847 | 0.0741 | 6.61 | 470.9 | 11366.8 | 136.228 |
| csm_int8wo_compiled | 3 | 1.3984 | 0.0339 | 6.56 | 470.9 | 4122.4 | 49.664 |
