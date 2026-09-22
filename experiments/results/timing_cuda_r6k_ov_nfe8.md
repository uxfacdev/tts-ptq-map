# CUDA timing / energy campaign (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition)

- 20 sentences x 5 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 3.79 W (after: 9.89 W, drift 161%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| omnivoice_fp16_nfe8_compiled | 5 | 0.0192 | 0.0003 | 2.45 | 3708.8 | 671.2 | 5.275 |
| omnivoice_bf16_nfe8_compiled | 5 | 0.0185 | 0.0004 | 2.43 | 3708.8 | 657.9 | 5.146 |
| omnivoice_int8dyn_lm_nfe8_compiled | 5 | 0.0213 | 0.0042 | 2.46 | 3560.8 | 851.3 | 6.698 |
