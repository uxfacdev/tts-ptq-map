# CUDA timing / energy campaign (NVIDIA L4)

> **INCOMPLETE - DO NOT CITE.** No clean repeats for: omnivoice_fp16_nfe8, omnivoice_bf16_nfe8, omnivoice_bf16_nfe32, omnivoice_int8dyn_lm_nfe32, omnivoice_int8wo_lm_nfe32, omnivoice_int8dyn_lm_nfe8, omnivoice_fp16_nfe8_compiled, omnivoice_int8dyn_lm_nfe8_compiled, omnivoice_int8wo_lm_nfe8_compiled. GPU idle floor drifted during the campaign. Rerun on an idle GPU.

- 12 sentences x 3 repeats, GPU 0, exclusive access verified at start
- GPU idle floor: 16.15 W (after: 20.66 W, drift 28%)
- Energy from NVML's hardware millijoule counter (per-GPU, exact), minus the idle floor over the same wall time.
- **Server-GPU numbers. The paper's on-device claim rides on `timing_mini.md`; these are the contrast axis, not a substitute.**

| cond | n_reps | rtf_median | rtf_sd | load_s_median | gpu_mem_mb_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|
| orpheus_bf16 | 3 | 3.1609 | 0.0304 | 93.19 | 470.9 | 15718.1 | 182.735 |
| orpheus_int8wo | 3 | 5.2974 | 0.0639 | 93.32 | 470.9 | 26265.9 | 302.363 |
| orpheus_int8wo_compiled | 3 | 1.7055 | 0.059 | 93.25 | 470.9 | 8701.7 | 101.466 |
| orpheus_bf16_compiled | 3 | 2.609 | 0.019 | 92.87 | 470.9 | 13018.3 | 152.559 |
