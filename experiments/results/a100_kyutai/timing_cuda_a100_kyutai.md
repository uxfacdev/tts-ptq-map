# CUDA timing / energy campaign (NVIDIA A100-SXM4-40GB)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: kyutai_int8dyn. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 41.76 W (after: 43.14 W, drift 3%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| kyutai_fp | 3 | 0.4199 | 0.0007 | 5.31 | 5369.6 | 2523.4 | 26.708 |
| kyutai_fp_nograph | 3 | 3.6735 | 0.0334 | 5.17 | 5271.6 | 3225.9 | 34.143 |
| kyutai_int8wo | 3 | 4.2979 | 0.0578 | 5.25 | 5469.6 | 4140.5 | 44.199 |
