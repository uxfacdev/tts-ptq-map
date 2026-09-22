# Timing / energy campaign (Mac mini M4 Pro, pinned threads)

- sentences per repeat: 20, repeats: 5, threads: 4, energy sampling: True
- foreign-load budget: 0.5 of 12 cores (start gate 95.8% idle)
- idle baseline (30s, quiet machine): 18.9 mW total (cpu 18.5 / gpu 0.4)
- idle re-measured after the campaign: 34.6 mW (drift 15.7 mW = 83% of baseline; void cap 74.7 mW = 1% of lowest condition power)
- `power_mw_median` is whole-SoC draw during synthesis; `energy_j_marginal` and `j_per_audio_s` subtract the idle baseline. powermetrics cannot attribute power per process, so these are machine-level marginals, not model-only figures.
- **2 repeats dropped** for foreign load > 0.5 cores (neighbour jobs on this box) or thermal pressure above Nominal. Medians below use only clean repeats.

| cond | n_reps | n_dropped_contended | foreign_cores_median | rtf_median | rtf_sd | load_s_median | rss_mb_median | power_mw_median | energy_j_marginal_median | j_per_audio_s_median |
|---|---|---|---|---|---|---|---|---|---|---|
| supertonic_fp32_nfe4 | 5 | 0 | 0.0 | 0.0765 | 0.0 | 0.21 | 609.9 | 18259.3 | 271.7 | 1.775 |
| supertonic_fp32_nfe8 | 5 | 0 | 0.0 | 0.1482 | 0.0001 | 0.22 | 607.2 | 19113.4 | 498.0 | 3.253 |
| supertonic_fp32_nfe12 | 5 | 0 | 0.0 | 0.22 | 0.0002 | 0.22 | 607.8 | 19522.4 | 720.7 | 4.707 |
| omnivoice_fp16_nfe4 | 4 | 1 | 0.0 | 0.1167 | 0.0003 | 2.67 | 3158.25 | 12030.05 | 282.2 | 2.2125 |
| omnivoice_fp16_nfe8 | 4 | 1 | 0.0 | 0.1949 | 0.0003 | 2.695 | 3170.55 | 14756.5 | 492.0 | 3.864 |
| omnivoice_fp16_nfe16 | 5 | 0 | 0.0 | 0.3567 | 0.0006 | 2.84 | 3119.9 | 17000.0 | 923.1 | 7.37 |
| omnivoice_fp16_nfe32 | 5 | 0 | 0.0 | 0.6716 | 0.0004 | 2.92 | 3145.7 | 19115.6 | 1773.6 | 14.138 |
| kokoro_fp32 | 5 | 0 | 0.0 | 0.0692 | 0.0004 | 2.04 | 2712.1 | 7490.6 | 143.0 | 0.993 |
| supertonic_dyn8_nfe8 | 5 | 0 | 0.0 | 0.3103 | 0.0019 | 0.38 | 329.0 | 9695.8 | 493.0 | 3.215 |
| supertonic_dyn8_nfe4 | 5 | 0 | 0.0 | 0.174 | 0.0004 | 0.38 | 329.1 | 9971.0 | 299.5 | 1.953 |
| supertonic_dyn8_novoc_nfe8 | 5 | 0 | 0.0 | 0.2184 | 0.0012 | 0.37 | 436.0 | 19074.2 | 712.1 | 4.645 |
| kokoro_dyn8 | 5 | 0 | 0.0 | 0.0772 | 0.0002 | 2.03 | 2722.0 | 8855.2 | 179.1 | 1.246 |
| kokoro_dyn8_nodecoder | 5 | 0 | 0.0 | 0.0773 | 0.0005 | 2.05 | 2716.3 | 9163.0 | 183.6 | 1.277 |
| supertonic_w4sim_nfe8 | 5 | 0 | 0.0 | 0.1515 | 0.0 | 0.22 | 603.2 | 18859.6 | 473.0 | 3.312 |
| omnivoice_w4_nfe32 | 5 | 0 | 0.0 | 0.646 | 0.0007 | 2.74 | 3172.5 | 19039.4 | 1773.6 | 13.595 |
| kokoro_w4 | 5 | 0 | 0.0 | 0.0695 | 0.0002 | 2.04 | 2724.1 | 7467.4 | 144.7 | 1.0 |
