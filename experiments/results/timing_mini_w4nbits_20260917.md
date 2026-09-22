# Timing / energy campaign (Mac mini M4 Pro, pinned threads)

- sentences per repeat: 20, repeats: 5, threads: 4, energy sampling: False
- foreign-load budget: 0.5 of 12 cores (start gate 95.8% idle)

| cond | n_reps | n_dropped_contended | foreign_cores_median | rtf_median | rtf_sd | load_s_median | rss_mb_median | power_mw_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|---|---|---|
| supertonic_fp32_nfe8 | 5 | 0 | 0.0 | 0.1484 | 0.0001 | 0.21 | 606.9 |  |  |  |
| supertonic_dyn8_novoc_nfe8 | 5 | 0 | 0.0 | 0.2185 | 0.0013 | 0.37 | 434.9 |  |  |  |
| supertonic_w4nbits_novoc_nfe8 | 5 | 0 | 0.0 | 0.0886 | 0.0 | 0.23 | 359.7 |  |  |  |
| supertonic_w4nbits_nfe8 | 5 | 0 | 0.0 | 0.0951 | 0.0002 | 0.23 | 274.5 |  |  |  |
