# Results index

Every number in the paper comes from `grid_lv3.csv` (one row per run, whisper large-v3 scoring) and `ci_lv3.csv` (paired bootstrap intervals against each run's own full-precision reference, 200 sentences, 10,000 resamples). Run names follow `<model>_<lang>_<quant>_<scope>[_<options>]`; a run directory under `runs/` holds its configuration, per-utterance scores and interval file.

The run directories are the ones the paper cites (every number, table cell and figure cell); records of further conditions from the same study are available from the authors on request.

## Whole-model 4-bit weights, English (paired dUTMOS vs fp; the run's WER in parentheses)

| model | fp UTMOS | fp WER | W4 per-channel | W4 group:128 |
|---|---|---|---|---|
| Supertonic V3 | 4.47 | 0.028 | -2.80 (0.060) | -2.80 (0.038) |
| OmniVoice | 4.40 | 0.030 | -1.87 (0.034) | -0.75 (0.033) |
| Kokoro | 4.52 | 0.030 | -0.07 (0.030) | -0.04 (0.029) |
| F5-TTS | 4.34 | 0.035 | -1.49 (0.037) | -0.85 (0.036) |
| StyleTTS 2 | 4.46 | 0.048 | -0.64 (0.047) | -0.06 (0.050) |
| MMS-TTS | 4.15 | 0.099 | -0.35 (0.122) | -0.18 (0.103) |
| Zonos | 4.30 | 0.043 | -1.17 (0.107) | -0.12 (0.045) |
| Dia | 3.61 | 0.200 | -1.21 (0.400) | -0.26 (0.277) |
| Orpheus | 4.25 | 0.037 | -0.31 (0.042) | -0.19 (0.047) |
| Kyutai TTS | 4.23 | 0.034 | -2.96 (1.114) | -2.99 (1.054) |
| CSM-1B | 4.02 | 0.057 | -2.75 (0.614) | -1.85 (0.116) |
| Chatterbox | 4.42 | 0.035 | -2.99 (0.039) | -0.70 (0.033) |
| VoxCPM | 4.15 | 0.043 | -2.88 (0.151) | -2.16 (0.042) |

## Files

| file | content |
|---|---|
| `grid_lv3.csv`, `grid_lv3.md` | every run: means of UTMOS, WER, CER, speaker similarity, MCD, RTF, peak RSS |
| `ci_lv3.csv`, `ci_lv3.md` | paired 95% intervals of the deltas against the run's fp reference |
| `seed_variance_lv3.csv` | across-seed spread of the paired deltas (two or three seed bases) |
| `proxies_lv3.csv`, `proxies_lv3.md` | NISQA-TTS and DNSMOS next to UTMOS, rank agreement per model |
| `timing_mini*.json`, `timing_mini*.md` | CPU timing and energy on the Mac mini M4 Pro (pinned threads, quiet-machine gates) |
| `timing_x86_*.json` | x86 CPU timing checks |
| `timing_cuda*.json`, `a100_*/`, `l4_*/` | GPU timing and energy (A100, L4, RTX PRO 6000) |
| `mixed_storage.md` | storage of the mixed-precision recipes |
| `listening_test_v2.csv`, `listening_test_v2.md`, `listening_test_v2_manifest.json` | the informal listening test (12 listeners) and its clip map (`analysis/make_listening_test.py`) |
| `bootstrap_ci.py`, `aggregate.py`, `metric_table.py`, `seed_variance.py` | the scripts that produce these tables from `runs/` |

## Numbers in the paper and the run records behind them

Each row is one number as it appears in the text, the section that uses it, and the run directory under `runs/` whose `ci_lv3.json` (paired delta) or `eval_summary_lv3.json` (absolute value) carries it. Table and figure cells come from the generator scripts named in `RESULTS.md` below and read the same directories.

| value | where | run |
|---|---|---|
| 0.028 | results, setup | `supertonic_en_fp32_all_nfe8_r6k` |
| 1.11 | results | `supertonic_en_dyn8_all_nfe8` |
| -0.041 | results | `supertonic_en_dyn8_novoc_nfe8` |
| 4.467 | results | `supertonic_en_dyn8mm_all_nfe8_r6k` |
| 0.029 | results | `supertonic_en_dyn8mm_all_nfe8_r6k` |
| 0.052 | results | `supertonic_ko_fp32_all_nfe8` |
| 1.27 | results | `supertonic_ko_dyn8_all_nfe8` |
| 4.473 | results, setup | `supertonic_en_fp32_all_nfe8_r6k` |
| 4.252 | results | `supertonic_en_mixed_voc8rest4_nfe8` |
| 4.398 | setup | `omnivoice_en_fp16_all_nfe32` |
| 4.524 | setup | `kokoro_en_fp32_all_r6k` |
| 1.363 | results | `omnivoice_en_w4_all_nfe32_ptensor` |
| 3.761 | results | `omnivoice_en_w4_all_nfe32_g128` |
| 0.030 | results, setup | `kokoro_en_fp32_all_r6k` |
| 0.261 | results | `kokoro_en_w4_all_ptensor_r6k` |
| -1.642 | results | `supertonic_en_w8sim_all_nfe8_ptensor` |
| -0.56 | results | `supertonic_en_w6sim_all_nfe8` |
| 0.032 | setup | `omnivoice_en_fp16_all_nfe32` |
| 2.8 | abstract, results | `supertonic_en_w4sim_all_nfe8_r6k` |
| -0.029 | results | `omnivoice_en_gptq_w4g128_nfe32_cuda` |
| -0.100 | results | `omnivoice_en_awq_w4g128_nfe32_cuda` |
| -0.093 | results | `omnivoice_en_w4g128_lm_nfe32_cuda` |
| -0.28 | results | `omnivoice_en_w4_lm_nfe32_cuda` |
| -0.99 | results | `omnivoice_en_w4_head_nfe32_cuda` |
| -0.64 | results | `omnivoice_en_w4smooth025_head_nfe32_cuda` |
| -0.39 | results | `omnivoice_en_w4g128_head_nfe32_cuda` |
| -0.17 | results | `omnivoice_en_w4_proj_nfe32_cuda` |
| -0.68 | results | `omnivoice_en_w4_codec_nfe32_cuda` |
| -0.12 | results | `omnivoice_en_w4g128_codec_nfe32_cuda` |
| -3.15 | results | `kokoro_en_w4_all_ptensor_r6k` |
| -2.98 | results | `supertonic_en_a8sim_ptensor_vocoder_nfe8_r6k` |
| 1.30 | results | `supertonic_en_a8sim_ptensor_vocoder_nfe8_r6k` |
| -0.20 | results | `supertonic_en_a8sim_pchannel_vocoder_nfe8_r6k` |
| -0.08 | results | `supertonic_en_a8sim_ptoken_vocoder_nfe8_r6k` |
| -0.64 | results | `styletts2_en_w4_all` |
| -0.11 | results | `styletts2_en_w4_decoder` |
| -0.20 | results | `styletts2_en_w4_nodecoder` |
| -2.99 | results | `kyutai_en_w4_depformer` |
| -1.38 | results | `kyutai_en_w6_depformer` |
| -0.04 | results | `kokoro_en_w4_all_g128_r6k` |
| -0.13 | results | `kokoro_en_w4a8sim_pchannel_all_g128_r6k` |
| -0.11 | results | `omnivoice_en_mixed_lm4head8_g128_nfe32_cuda` |
| -0.18 | results | `omnivoice_en_w4a8sim_pchannel_all_g128_nfe32_cuda` |
| 0.034 | table_calib | `kyutai_en_fp_all` |
| -0.02 | results | `kyutai_en_w8_depformer` |
| -2.99 | results | `kyutai_en_w4_depformer_g32` |
| 0.07 | abstract, results | `kokoro_en_w4_all_r6k` |
| -2.31 | results | `omnivoice_en_a8sim_ptensor_proj_nfe32_cuda` |
| 0.16 | results | `dia_en_w4_all` |
| -0.93 | results | `omnivoice_en_w4_nocodec_nfe32_cuda` |
| -0.01 | results | `chatterbox_en_w4_lm` |
| -2.17 | results | `chatterbox_en_w4_flow` |
| -0.55 | results | `chatterbox_en_w4_flow_g128` |
| -0.02 | results | `chatterbox_en_mixed_t3-4_s3gen8` |
| 0.00 | results | `chatterbox_en_int4wo_t3` |
| 0.043 | table_calib | `voxcpm_en_fp_all` |
| -2.73 | results | `voxcpm_en_w4_dit` |
| 0.14 | table_calib | `voxcpm_en_w4_dit` |
| -1.25 | results | `voxcpm_en_w4_vae` |
| -1.26 | results | `voxcpm_en_w4_dit_g128` |
| -0.25 | results | `voxcpm_en_w4_vae_g128` |
| -0.21 | results | `voxcpm_en_mixed_lm4g128_dit8_vae8` |
| 0.03 | results | `voxcpm_en_int4wo_lm` |
| -0.48 | results | `f5_en_w4_vocoder_nfe32_g128` |
| -0.07 | results | `f5_en_w4_vocoder_gptq_g128_nfe32` |
| 0.13 | table_calib | `kyutai_en_w4_depformer_smooth` |
| -2.98 | results | `kyutai_en_w4_depformer_g128` |
| -0.08 | results | `kyutai_en_w4_depformer_gptq_g128` |
| 1.14 | table_calib | `kyutai_en_w4_depformer` |
| 0.17 | results | `csm_en_a8sim_pchannel_all` |
| -3.10 | results | `f5_en_a8sim_ptensor_all_nfe32` |
| -2.99 | results | `kyutai_en_a8sim_ptensor_all` |
| -2.64 | results | `csm_en_a8sim_ptensor_all` |
| -1.36 | results | `zonos_en_a8sim_ptensor_all` |
| 0.08 | results | `dia_en_a8sim_ptensor_all` |
| 0.29 | results | `styletts2_en_a8sim_ptensor_all` |
| -2.38 | results | `supertonic_en_w4nbits_all_nfe8_r6k` |
| -0.07 | results | `supertonic_en_w4nbits_novoc_nfe8_r6k` |
| 0.033 | results | `supertonic_en_w4nbits_novoc_nfe8_r6k` |
| -0.10 | results | `supertonic_en_w4sim_novoc_g128_nfe8_r6k` |
| -0.14 | results | `omnivoice_en_int4wo_lm_nfe32_cuda` |
| -0.09 | results | `omnivoice_en_w4g128_lm_nfe32_cuda` |
| +0.013 | results | `omnivoice_ko_int4wo_lm_nfe32_cuda` |
| 0.01 | results | `orpheus_en_int4wo_compiled` |
| -2.81 | results | `kyutai_en_int4wo` |
| -1.02 | results | `csm_en_int4wo_compiled` |
| -0.41 | results | `voxcpm_en_w4_dit_gptq_g128` |
| -1.01 | results | `voxcpm_en_w4_all_g128_gptqdit_smoothvae` |
| -0.42 | results | `chatterbox_en_w4_noflow` |
| -1.75 | results | `voxcpm_en_w4_nodit` |
| -2.87 | results | `supertonic_en_w4sim_vocoder_nfe8` |
| -0.17 | results | `supertonic_en_w4sim_vector_estimator_nfe8` |
| -0.01 | results | `supertonic_en_w8a8sim_pchannel_novoc_nfe8_r6k` |
| -0.07 | results | `kokoro_en_w8a8sim_pchannel_all_r6k` |
| -0.06 | results | `omnivoice_en_w8a8sim_pchannel_all_nfe32_cuda` |
| -0.10 | results | `supertonic_en_w4sim_novoc_g128_nfe8_r6k` |
| -0.10 | results | `supertonic_en_w4a8sim_pchannel_novoc_g128_nfe8_r6k` |
| 0.035 | table_calib | `f5_en_fp32_all_nfe32` |
| -0.003 | results | `kokoro_en_w6_all_r6k` |
| -0.03 | results | `omnivoice_en_w6_all_nfe32` |
| -0.05 | results | `zonos_en_w4_nolm` |
| -0.27 | results | `dia_en_w4_nolm` |

