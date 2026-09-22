# CUDA timing / energy campaign (NVIDIA L4)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: kyutai_int8dyn. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 16.33 W (after: 20.72 W, drift 27%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| kyutai_fp | 3 | 0.5652 | 0.0018 | 4.97 | 5040.9 | 2744.0 | 28.945 |
| kyutai_fp_nograph | 3 | 3.8512 | 0.0602 | 5.02 | 4942.9 | 9100.2 | 95.993 |
| kyutai_int8wo | 3 | 4.4655 | 0.0839 | 4.91 | 5140.9 | 10709.2 | 111.741 |
