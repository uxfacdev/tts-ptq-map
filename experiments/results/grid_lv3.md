# Aggregated grid results

**Read the `rtf` / `rss_mb` columns with care.** Every `w8/w6/w4/w8sim/w6sim/w4sim/mixed` row is *simulated* quantization: weights carry quantization noise but are dequantized back, so the model still executes in its original dtype. Those rows therefore show quantization's effect on QUALITY only - their RTF and memory are the fp baseline's, plus measurement noise, and must never be read as a speed or footprint result. Only `quant=dyn8` and `quant=stat8` rows execute real int8 kernels. Authoritative system metrics come from the pinned-thread, quiet-machine campaign in `results/timing_mini.md`; the RTFs here were collected under contention.

**`rss_mb` here is worse than contended - it is invalid for any row whose ONNX variant was built in the same process.** Variant construction (`quantize_dynamic` / `quantize_static`) runs before synthesis, so its allocations land in the same `ru_maxrss` and the row reports the quantizer's peak rather than the model's: `supertonic_en_dyn8_novoc_nfe8` shows 1785 MB having built its own variant, against 362 MB for `dyn8_all` from cache. Read footprint only from `results/timing_mini.md`, where a discarded warm-up builds the variant before measurement begins.

| run | model | lang | quant | scheme | scope | nfe | n | utmos | wer | cer | sim | mfccd | rtf | load_s | rss_mb | asr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| auk_en_fp_all_nfe16 | auk-1.5b | en | none | per_channel | all | 16 | 200 | 4.429 | 0.035 | 0.022 |  |  | 0.143 | 10.490 | 13946.300 | large-v3 |
| auk_en_w4_all_nfe16 | auk-1.5b | en | w4 | per_channel | all | 16 | 200 | 3.820 | 0.055 | 0.029 | 0.971 | 311.979 | 0.142 | 11.000 | 13943.900 | large-v3 |
| auk_en_w4_all_g128_gptqencdit_smoothvae | auk-1.5b | en | mixed | group:128 | mixed:encoder=4,dit=4,vae=4 | 32 | 200 | 4.391 | 0.038 | 0.021 | 0.993 | 171.811 | 0.273 | 10.250 | 13944.700 | large-v3 |
| auk_en_mixed_enc4_dit4_vae8_g128 | auk-1.5b | en | mixed | group:128 | mixed:encoder=4,dit=4,vae=8 | 32 | 200 | 4.398 | 0.035 | 0.020 | 0.995 | 125.745 | 0.269 | 10.630 | 13949.000 | large-v3 |
| auk_en_mixed_enc4g128_dit8_vae8 | auk-1.5b | en | mixed | group:128 | mixed:encoder=4,dit=8,vae=8 | 32 | 200 | 4.441 | 0.037 | 0.021 | 0.997 | 91.689 | 0.267 | 10.560 | 13948.000 | large-v3 |
| auk_en_mixed_enc4_dit8_vae8 | auk-1.5b | en | mixed | per_channel | mixed:encoder=4,dit=8,vae=8 | 32 | 200 | 4.410 | 0.049 | 0.027 | 0.992 | 181.375 | 0.270 | 11.540 | 13944.700 | large-v3 |
| auk_en_fp_all | auk-1.5b | en | none | per_channel | all | 32 | 200 | 4.445 | 0.035 | 0.021 |  |  | 0.270 | 14.410 | 13946.400 | large-v3 |
| auk_en_fp_all_sb661 | auk-1.5b | en | none | per_channel | all | 32 | 200 | 4.442 | 0.035 | 0.020 |  |  | 0.269 | 11.130 | 13946.600 | large-v3 |
| auk_en_fp_instruct | auk-1.5b | en | none | per_channel | all | 32 | 200 | 4.218 | 0.035 | 0.023 |  |  | 0.138 | 12.410 | 13945.400 | large-v3 |
| auk_en_int4wo_enclm | auk-1.5b | en | none | per_channel | all | 32 | 200 | 4.444 | 0.036 | 0.020 | 0.998 | 62.115 | 0.278 | 10.410 | 13946.700 | large-v3 |
| auk_en_int8wo_enclm | auk-1.5b | en | none | per_channel | all | 32 | 200 | 4.449 | 0.035 | 0.021 | 1.000 | 13.844 | 0.273 | 10.310 | 13948.900 | large-v3 |
| auk_en_w4_all_g128 | auk-1.5b | en | w4 | group:128 | all | 32 | 200 | 4.328 | 0.035 | 0.021 | 0.992 | 208.210 | 0.270 | 10.210 | 13950.100 | large-v3 |
| auk_en_w4_dit_g128 | auk-1.5b | en | w4 | group:128 | dit | 32 | 200 | 4.412 | 0.037 | 0.021 | 0.997 | 106.541 | 0.267 | 11.000 | 13949.300 | large-v3 |
| auk_en_w4_dit_gptq_g128 | auk-1.5b | en | w4 | group:128 | dit | 32 | 200 | 4.440 | 0.034 | 0.021 | 0.998 | 76.994 | 0.274 | 11.140 | 13944.400 | large-v3 |
| auk_en_w4_encoder_g128 | auk-1.5b | en | w4 | group:128 | encoder | 32 | 200 | 4.440 | 0.036 | 0.020 | 0.997 | 90.884 | 0.267 | 11.040 | 13945.400 | large-v3 |
| auk_en_w4_encoder_gptq_g128 | auk-1.5b | en | w4 | group:128 | encoder | 32 | 200 | 4.439 | 0.035 | 0.021 | 0.998 | 68.686 | 0.273 | 10.310 | 13948.700 | large-v3 |
| auk_en_w4_vae_g128 | auk-1.5b | en | w4 | group:128 | vae | 32 | 200 | 4.396 | 0.034 | 0.020 | 0.994 | 178.173 | 0.266 | 10.730 | 13947.500 | large-v3 |
| auk_en_w4_vae_smooth_g128 | auk-1.5b | en | w4 | group:128 | vae | 32 | 200 | 4.406 | 0.035 | 0.021 | 0.995 | 158.062 | 0.271 | 10.860 | 13949.600 | large-v3 |
| auk_en_w4_vae_dec_g128 | auk-1.5b | en | w4 | group:128 | vae_dec | 32 | 200 | 4.415 | 0.035 | 0.022 | 0.999 | 79.217 | 0.268 | 10.960 | 13947.900 | large-v3 |
| auk_en_w4_all | auk-1.5b | en | w4 | per_channel | all | 32 | 200 | 3.834 | 0.053 | 0.028 | 0.970 | 315.732 | 0.269 | 11.010 | 13943.100 | large-v3 |
| auk_en_w4_all_sb661 | auk-1.5b | en | w4 | per_channel | all | 32 | 200 | 3.856 | 0.056 | 0.030 | 0.967 | 347.104 | 0.272 | 10.420 | 13948.600 | large-v3 |
| auk_en_w4_instruct | auk-1.5b | en | w4 | per_channel | all | 32 | 200 | 3.640 | 0.148 | 0.103 | 0.915 | 504.810 | 0.154 | 11.200 | 13944.200 | large-v3 |
| auk_en_w4_attn | auk-1.5b | en | w4 | per_channel | attn | 32 | 200 | 4.444 | 0.035 | 0.020 | 0.997 | 91.709 | 0.269 | 11.310 | 13947.000 | large-v3 |
| auk_en_w4_dit | auk-1.5b | en | w4 | per_channel | dit | 32 | 200 | 4.381 | 0.035 | 0.021 | 0.993 | 150.853 | 0.271 | 10.640 | 13947.800 | large-v3 |
| auk_en_w4_dit_gptq | auk-1.5b | en | w4 | per_channel | dit | 32 | 200 | 4.433 | 0.036 | 0.021 | 0.998 | 90.388 | 0.274 | 10.630 | 13946.800 | large-v3 |
| auk_en_w4_dit_double | auk-1.5b | en | w4 | per_channel | dit_double | 32 | 200 | 4.436 | 0.038 | 0.022 | 0.998 | 82.919 | 0.267 | 10.470 | 13948.400 | large-v3 |
| auk_en_w4_dit_io | auk-1.5b | en | w4 | per_channel | dit_io | 32 | 200 | 4.425 | 0.036 | 0.020 | 0.998 | 84.805 | 0.268 | 12.210 | 13945.200 | large-v3 |
| auk_en_w4_dit_single | auk-1.5b | en | w4 | per_channel | dit_single | 32 | 200 | 4.419 | 0.035 | 0.020 | 0.995 | 122.152 | 0.267 | 10.310 | 13950.000 | large-v3 |
| auk_en_w4_enc_audio | auk-1.5b | en | w4 | per_channel | enc_audio | 32 | 200 | 4.434 | 0.035 | 0.021 | 0.997 | 86.438 | 0.268 | 10.570 | 13948.200 | large-v3 |
| auk_en_w4_enc_lm | auk-1.5b | en | w4 | per_channel | enc_lm | 32 | 200 | 4.423 | 0.049 | 0.026 | 0.993 | 173.598 | 0.267 | 10.400 | 13945.900 | large-v3 |
| auk_en_w4_encoder | auk-1.5b | en | w4 | per_channel | encoder | 32 | 200 | 4.408 | 0.048 | 0.026 | 0.992 | 181.414 | 0.271 | 14.410 | 13947.900 | large-v3 |
| auk_en_w4_ffn | auk-1.5b | en | w4 | per_channel | ffn | 32 | 200 | 4.417 | 0.036 | 0.021 | 0.996 | 114.260 | 0.268 | 10.520 | 13948.800 | large-v3 |
| auk_en_w4_vae | auk-1.5b | en | w4 | per_channel | vae | 32 | 200 | 4.224 | 0.035 | 0.020 | 0.984 | 224.850 | 0.270 | 14.440 | 13945.800 | large-v3 |
| auk_en_w4_vae_dec | auk-1.5b | en | w4 | per_channel | vae_dec | 32 | 200 | 4.374 | 0.036 | 0.021 | 0.997 | 111.885 | 0.269 | 12.580 | 13945.200 | large-v3 |
| auk_en_w4_vae_dec_smooth | auk-1.5b | en | w4 | per_channel | vae_dec | 32 | 200 | 4.397 | 0.034 | 0.021 | 0.996 | 108.051 | 0.270 | 11.450 | 13944.000 | large-v3 |
| auk_en_w4_vae_enc | auk-1.5b | en | w4 | per_channel | vae_enc | 32 | 200 | 4.353 | 0.035 | 0.020 | 0.987 | 209.365 | 0.267 | 11.610 | 13944.800 | large-v3 |
| auk_en_w4_all_ptensor | auk-1.5b | en | w4 | per_tensor | all | 32 | 200 | 1.326 | 0.995 | 0.921 | 0.413 | 830.323 | 0.268 | 11.240 | 13948.000 | large-v3 |
| auk_en_w6_all | auk-1.5b | en | w6 | per_channel | all | 32 | 200 | 4.444 | 0.036 | 0.021 | 0.998 | 81.356 | 0.282 | 12.300 | 13947.000 | large-v3 |
| auk_en_w8_all | auk-1.5b | en | w8 | per_channel | all | 32 | 200 | 4.446 | 0.034 | 0.020 | 1.000 | 28.831 | 0.271 | 11.130 | 13948.200 | large-v3 |
| auk_en_w8_dit | auk-1.5b | en | w8 | per_channel | dit | 32 | 200 | 4.446 | 0.035 | 0.021 | 1.000 | 18.369 | 0.267 | 10.370 | 13947.200 | large-v3 |
| auk_en_w8_encoder | auk-1.5b | en | w8 | per_channel | encoder | 32 | 200 | 4.445 | 0.034 | 0.021 | 1.000 | 18.513 | 0.267 | 10.570 | 13946.700 | large-v3 |
| auk_en_w8_vae | auk-1.5b | en | w8 | per_channel | vae | 32 | 200 | 4.444 | 0.034 | 0.021 | 1.000 | 18.878 | 0.267 | 10.260 | 13948.400 | large-v3 |
| auk_en_fp_all_nfe8 | auk-1.5b | en | none | per_channel | all | 8 | 200 | 4.198 | 0.036 | 0.022 |  |  | 0.081 | 11.420 | 13945.100 | large-v3 |
| auk_en_w4_all_nfe8 | auk-1.5b | en | w4 | per_channel | all | 8 | 200 | 3.588 | 0.057 | 0.029 | 0.968 | 322.549 | 0.078 | 13.870 | 13946.900 | large-v3 |
| aukflash_en_mixed_enc4g128_dit8_vae8 | auk-flash | en | mixed | group:128 | mixed:encoder=4,dit=8,vae=8 | 4 | 200 | 4.451 | 0.035 | 0.022 | 0.997 | 92.947 | 0.037 | 11.470 | 13941.900 | large-v3 |
| aukflash_en_fp_all | auk-flash | en | none | per_channel | all | 4 | 200 | 4.458 | 0.035 | 0.021 |  |  | 0.038 | 14.530 | 13941.800 | large-v3 |
| aukflash_en_w4_all_g128 | auk-flash | en | w4 | group:128 | all | 4 | 200 | 3.143 | 0.051 | 0.031 | 0.956 | 288.660 | 0.042 | 10.340 | 13947.600 | large-v3 |
| aukflash_en_w4_dit_g128 | auk-flash | en | w4 | group:128 | dit | 4 | 200 | 3.285 | 0.069 | 0.033 | 0.963 | 245.940 | 0.035 | 10.530 | 13947.400 | large-v3 |
| aukflash_en_w4_dit_gptq_g128 | auk-flash | en | w4 | group:128 | dit | 4 | 200 | 4.451 | 0.035 | 0.021 | 0.998 | 81.963 | 0.044 | 10.570 | 13945.100 | large-v3 |
| aukflash_en_w4_all | auk-flash | en | w4 | per_channel | all | 4 | 200 | 2.065 | 0.112 | 0.070 | 0.920 | 360.346 | 0.041 | 13.660 | 13944.200 | large-v3 |
| aukflash_en_w4_dit | auk-flash | en | w4 | per_channel | dit | 4 | 200 | 2.781 | 0.053 | 0.032 | 0.945 | 277.191 | 0.040 | 10.880 | 13947.300 | large-v3 |
| aukflash_en_w4_encoder | auk-flash | en | w4 | per_channel | encoder | 4 | 200 | 4.428 | 0.042 | 0.024 | 0.993 | 153.810 | 0.043 | 10.350 | 13948.100 | large-v3 |
| aukflash_en_w6_all | auk-flash | en | w6 | per_channel | all | 4 | 200 | 4.421 | 0.036 | 0.021 | 0.996 | 115.718 | 0.038 | 11.420 | 13945.600 | large-v3 |
| aukflash_en_w8_all | auk-flash | en | w8 | per_channel | all | 4 | 200 | 4.452 | 0.035 | 0.021 | 0.999 | 36.643 | 0.039 | 10.430 | 13946.900 | large-v3 |
| chatterbox_en_mixed_t3-4g128_s3gen8 | chatterbox | en | mixed | group:128 | mixed:t3=4,s3gen=8 |  | 200 | 4.436 | 0.034 | 0.021 | 0.983 | 281.907 | 0.542 | 31.650 | 5428.900 | large-v3 |
| chatterbox_en_mixed_t3-4_flow4_voc8 | chatterbox | en | mixed | per_channel | mixed:t3=4,flow=4,vocoder=8 |  | 200 | 2.318 | 0.039 | 0.023 | 0.960 | 477.910 | 0.525 | 20.280 | 5430.600 | large-v3 |
| chatterbox_en_mixed_t3-4_s3gen8 | chatterbox | en | mixed | per_channel | mixed:t3=4,s3gen=8 |  | 200 | 4.405 | 0.035 | 0.021 | 0.982 | 289.248 | 0.558 | 18.940 | 5428.900 | large-v3 |
| chatterbox_en_mixed_t3-4_s3gen8_sb991 | chatterbox | en | mixed | per_channel | mixed:t3=4,s3gen=8 |  | 200 | 4.409 | 0.036 | 0.021 | 0.983 | 290.768 | 0.330 | 7.520 | 5435.400 | large-v3 |
| chatterbox_en_mixed_t3-4_s3gen8_sb992 | chatterbox | en | mixed | per_channel | mixed:t3=4,s3gen=8 |  | 200 | 4.406 | 0.035 | 0.022 | 0.982 | 289.845 | 0.343 | 7.440 | 5436.400 | large-v3 |
| chatterbox_en_w4_noflow | chatterbox | en | mixed | per_channel | mixed:t3=4,vocoder=4 |  | 200 | 4.001 | 0.033 | 0.019 | 0.978 | 355.463 | 0.283 | 6.680 | 5435.800 | large-v3 |
| chatterbox_en_fp_all | chatterbox | en | none | per_channel | all |  | 200 | 4.421 | 0.035 | 0.021 |  |  | 0.473 | 27.150 | 5429.200 | large-v3 |
| chatterbox_en_fp_all_sb991 | chatterbox | en | none | per_channel | all |  | 200 | 4.421 | 0.035 | 0.022 | 0.983 | 290.187 | 0.479 | 22.090 | 5427.900 | large-v3 |
| chatterbox_en_fp_all_sb992 | chatterbox | en | none | per_channel | all |  | 200 | 4.413 | 0.033 | 0.022 |  |  | 0.332 | 7.230 | 5436.900 | large-v3 |
| chatterbox_en_int4wo_t3 | chatterbox | en | none | per_channel | all |  | 200 | 4.425 | 0.032 | 0.022 | 0.983 | 277.707 | 0.488 | 7.430 | 5434.100 | large-v3 |
| chatterbox_en_int8wo_t3 | chatterbox | en | none | per_channel | all |  | 200 | 4.424 | 0.036 | 0.021 | 0.991 | 171.961 | 0.614 | 9.630 | 5429.700 | large-v3 |
| chatterbox_en_w4_all_g128 | chatterbox | en | w4 | group:128 | all |  | 200 | 3.725 | 0.033 | 0.020 | 0.964 | 369.082 | 0.340 | 7.270 | 5434.400 | large-v3 |
| chatterbox_en_w4_flow_g128 | chatterbox | en | w4 | group:128 | flow |  | 200 | 3.876 | 0.035 | 0.021 | 0.978 | 245.067 | 0.314 | 7.680 | 5432.700 | large-v3 |
| chatterbox_en_w4_vocoder_g128 | chatterbox | en | w4 | group:128 | vocoder |  | 200 | 4.363 | 0.034 | 0.020 | 0.996 | 127.030 | 0.333 | 8.090 | 5433.300 | large-v3 |
| chatterbox_en_w4_all | chatterbox | en | w4 | per_channel | all |  | 200 | 1.429 | 0.039 | 0.022 | 0.947 | 509.032 | 0.506 | 12.660 | 5429.000 | large-v3 |
| chatterbox_en_w4_all_sb991 | chatterbox | en | w4 | per_channel | all |  | 200 | 1.401 | 0.039 | 0.023 | 0.944 | 513.245 | 0.458 | 19.540 | 5429.000 | large-v3 |
| chatterbox_en_w4_all_sb992 | chatterbox | en | w4 | per_channel | all |  | 200 | 1.399 | 0.034 | 0.021 | 0.948 | 510.480 | 0.326 | 7.150 | 5435.500 | large-v3 |
| chatterbox_en_w4_flow | chatterbox | en | w4 | per_channel | flow |  | 200 | 2.251 | 0.034 | 0.020 | 0.970 | 410.974 | 0.278 | 6.670 | 5434.800 | large-v3 |
| chatterbox_en_w4_lm | chatterbox | en | w4 | per_channel | lm |  | 200 | 4.408 | 0.032 | 0.019 | 0.983 | 291.017 | 0.302 | 8.100 | 5436.400 | large-v3 |
| chatterbox_en_w4_lmheads | chatterbox | en | w4 | per_channel | lm_heads |  | 200 | 4.423 | 0.034 | 0.021 | 0.985 | 265.663 | 0.290 | 6.670 | 5436.200 | large-v3 |
| chatterbox_en_w4_s3gen | chatterbox | en | w4 | per_channel | s3gen |  | 200 | 1.391 | 0.038 | 0.023 | 0.955 | 458.930 | 0.327 | 7.350 | 5434.100 | large-v3 |
| chatterbox_en_w4_vocoder | chatterbox | en | w4 | per_channel | vocoder |  | 200 | 4.023 | 0.035 | 0.020 | 0.992 | 242.329 | 0.316 | 7.460 | 5435.800 | large-v3 |
| chatterbox_en_w4_all_ptensor | chatterbox | en | w4 | per_tensor | all |  | 200 | 1.403 | 0.990 | 0.845 | 0.346 | 525.554 | 0.488 | 34.160 | 5426.600 | large-v3 |
| chatterbox_en_w6_all | chatterbox | en | w6 | per_channel | all |  | 200 | 4.315 | 0.035 | 0.021 | 0.984 | 268.856 | 0.475 | 14.390 | 5429.100 | large-v3 |
| chatterbox_en_w8_all | chatterbox | en | w8 | per_channel | all |  | 200 | 4.413 | 0.038 | 0.022 | 0.990 | 184.390 | 0.453 | 9.950 | 5431.600 | large-v3 |
| csm_en_mixed_nocodec4codec8 | csm-1b | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 1.602 | 0.439 | 0.343 | 0.699 | 701.971 | 2.162 | 8.000 | 11491.400 | large-v3 |
| csm_en_w4a8sim_pchannel_nocodec4codec8 | csm-1b | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 1.571 | 0.509 | 0.387 | 0.703 | 648.392 | 2.719 | 6.610 | 11497.400 | large-v3 |
| csm_en_a8sim_pchannel_all | csm-1b | en | none | per_channel | all |  | 200 | 3.854 | 0.064 | 0.044 | 0.843 | 403.140 | 2.002 | 13.570 | 11497.300 | large-v3 |
| csm_en_a8sim_ptensor_all | csm-1b | en | none | per_channel | all |  | 200 | 1.383 | 1.310 | 1.085 | 0.617 | 501.125 | 2.452 | 6.700 | 11495.000 | large-v3 |
| csm_en_fp_all | csm-1b | en | none | per_channel | all |  | 200 | 4.024 | 0.057 | 0.041 |  |  | 2.785 | 8.070 | 11489.200 | large-v3 |
| csm_en_int4wo_compiled | csm-1b | en | none | per_channel | all |  | 200 | 3.004 | 0.118 | 0.127 | 0.722 | 594.573 | 1.260 | 20.460 | 11498.300 | large-v3 |
| csm_en_int8wo_compiled | csm-1b | en | none | per_channel | all |  | 200 | 3.996 | 0.077 | 0.053 | 0.827 | 419.962 | 1.497 | 7.900 | 11493.600 | large-v3 |
| csm_en_w4_all_g128 | csm-1b | en | w4 | group:128 | all |  | 200 | 2.173 | 0.116 | 0.076 | 0.725 | 556.914 | 2.887 | 7.860 | 11493.800 | large-v3 |
| csm_en_w4_codec_g128 | csm-1b | en | w4 | group:128 | codec |  | 200 | 2.914 | 0.059 | 0.043 | 0.961 | 276.747 | 2.538 | 8.930 | 11493.600 | large-v3 |
| csm_en_w4_depth_g128 | csm-1b | en | w4 | group:128 | depth |  | 200 | 3.220 | 0.098 | 0.067 | 0.766 | 575.274 | 2.478 | 7.520 | 11490.100 | large-v3 |
| csm_en_w4_lm_g128 | csm-1b | en | w4 | group:128 | lm |  | 200 | 3.988 | 0.065 | 0.043 | 0.761 | 482.078 | 2.185 | 8.150 | 11492.300 | large-v3 |
| csm_en_w4_lm_g128x2l | csm-1b | en | w4 | group:128:2l | lm |  | 200 | 3.982 | 0.074 | 0.048 | 0.779 | 483.026 | 2.033 | 8.110 | 11494.600 | large-v3 |
| csm_en_w4_all | csm-1b | en | w4 | per_channel | all |  | 200 | 1.274 | 0.614 | 0.458 | 0.654 | 596.829 | 2.365 | 8.570 | 11491.100 | large-v3 |
| csm_en_w4_codec | csm-1b | en | w4 | per_channel | codec |  | 200 | 1.874 | 0.067 | 0.047 | 0.930 | 358.692 | 2.500 | 7.390 | 11495.000 | large-v3 |
| csm_en_w4_depth | csm-1b | en | w4 | per_channel | depth |  | 200 | 2.114 | 0.189 | 0.232 | 0.716 | 627.050 | 2.936 | 8.120 | 11492.300 | large-v3 |
| csm_en_w4_lm | csm-1b | en | w4 | per_channel | lm |  | 200 | 3.376 | 0.120 | 0.079 | 0.760 | 592.214 | 2.433 | 7.650 | 11494.700 | large-v3 |
| csm_en_w4_nocodec | csm-1b | en | w4 | per_channel | nocodec |  | 200 | 1.615 | 0.439 | 0.348 | 0.699 | 706.537 | 3.340 | 21.280 | 11490.400 | large-v3 |
| csm_en_w4_all_ptensor | csm-1b | en | w4 | per_tensor | all |  | 200 | 1.396 | 0.995 | 0.921 | 0.378 | 538.100 | 2.810 | 7.550 | 11492.700 | large-v3 |
| csm_en_w8_all | csm-1b | en | w8 | per_channel | all |  | 200 | 4.015 | 0.091 | 0.060 | 0.843 | 409.468 | 2.291 | 8.230 | 11492.300 | large-v3 |
| dia_en_mixed_nocodec4codec8 | dia-1.6b-0626 | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 2.574 | 0.422 | 0.376 | 0.696 | 665.868 | 0.496 | 9.780 | 9934.400 | large-v3 |
| dia_en_a8sim_pchannel_all | dia-1.6b-0626 | en | none | per_channel | all |  | 200 | 3.596 | 0.202 | 0.177 | 0.862 | 444.836 | 0.456 | 15.830 | 9936.100 | large-v3 |
| dia_en_a8sim_ptensor_all | dia-1.6b-0626 | en | none | per_channel | all |  | 200 | 3.535 | 0.230 | 0.198 | 0.837 | 431.872 | 0.433 | 5.420 | 9937.800 | large-v3 |
| dia_en_fp_all | dia-1.6b-0626 | en | none | per_channel | all |  | 200 | 3.612 | 0.200 | 0.171 |  |  | 0.816 | 10.880 | 9933.000 | large-v3 |
| dia_en_fp_all_sb881 | dia-1.6b-0626 | en | none | per_channel | all |  | 200 | 3.496 | 0.245 | 0.205 |  |  | 0.648 | 15.350 | 9931.800 | large-v3 |
| dia_en_w4_all_g128 | dia-1.6b-0626 | en | w4 | group:128 | all |  | 200 | 3.355 | 0.277 | 0.243 | 0.750 | 560.865 | 0.637 | 13.810 | 9930.500 | large-v3 |
| dia_en_w4a8sim_pchannel_all_g128 | dia-1.6b-0626 | en | w4 | group:128 | all |  | 200 | 3.413 | 0.238 | 0.202 | 0.749 | 548.144 | 0.424 | 5.300 | 9937.800 | large-v3 |
| dia_en_w4_codec_g128 | dia-1.6b-0626 | en | w4 | group:128 | codec |  | 200 | 3.586 | 0.209 | 0.183 | 0.842 | 468.830 | 0.500 | 9.860 | 9934.800 | large-v3 |
| dia_en_w4_all_g128x2l | dia-1.6b-0626 | en | w4 | group:128:2l | all |  | 200 | 3.333 | 0.252 | 0.220 | 0.753 | 563.573 | 1.097 | 17.230 | 9928.700 | large-v3 |
| dia_en_w4_all_g256 | dia-1.6b-0626 | en | w4 | group:256 | all |  | 200 | 3.276 | 0.263 | 0.232 | 0.730 | 582.428 | 0.719 | 16.440 | 9928.200 | large-v3 |
| dia_en_w4_all | dia-1.6b-0626 | en | w4 | per_channel | all |  | 200 | 2.403 | 0.400 | 0.459 | 0.699 | 675.157 | 0.667 | 11.490 | 9930.000 | large-v3 |
| dia_en_w4_all_sb881 | dia-1.6b-0626 | en | w4 | per_channel | all |  | 200 | 2.366 | 0.401 | 0.521 | 0.672 | 699.781 | 0.622 | 10.750 | 9933.100 | large-v3 |
| dia_en_w4_codec | dia-1.6b-0626 | en | w4 | per_channel | codec |  | 200 | 3.424 | 0.206 | 0.179 | 0.851 | 468.946 | 0.657 | 10.200 | 9929.600 | large-v3 |
| dia_en_w4_encoder | dia-1.6b-0626 | en | w4 | per_channel | encoder |  | 200 | 3.431 | 0.309 | 0.336 | 0.748 | 533.192 | 0.780 | 11.210 | 9934.300 | large-v3 |
| dia_en_w4_lm | dia-1.6b-0626 | en | w4 | per_channel | lm |  | 200 | 2.818 | 0.392 | 0.392 | 0.720 | 647.529 | 1.003 | 14.310 | 9933.500 | large-v3 |
| dia_en_w4_nocodec | dia-1.6b-0626 | en | w4 | per_channel | nocodec |  | 200 | 2.502 | 0.489 | 0.460 | 0.701 | 668.404 | 0.545 | 10.210 | 9929.500 | large-v3 |
| dia_en_w4_nolm | dia-1.6b-0626 | en | w4 | per_channel | nolm |  | 200 | 3.338 | 0.272 | 0.234 | 0.751 | 542.491 | 0.419 | 5.580 | 9935.700 | large-v3 |
| dia_en_w4_all_ptensor | dia-1.6b-0626 | en | w4 | per_tensor | all |  | 200 | 1.555 | 0.996 | 0.899 | 0.569 | 626.637 | 2.587 | 11.230 | 9933.900 | large-v3 |
| dia_en_w8_all | dia-1.6b-0626 | en | w8 | per_channel | all |  | 200 | 3.543 | 0.203 | 0.177 | 0.791 | 483.905 | 0.744 | 9.580 | 9933.900 | large-v3 |
| f5_en_fp32_all_nfe16 | f5tts-v1-base-335m | en | none | per_channel | all | 16 | 200 | 4.367 | 0.037 | 0.023 |  |  | 0.041 | 5.610 | 2937.400 | large-v3 |
| f5_en_w4_all_nfe16 | f5tts-v1-base-335m | en | w4 | per_channel | all | 16 | 200 | 3.038 | 0.035 | 0.023 | 0.969 | 229.960 | 0.043 | 5.110 | 2902.600 | large-v3 |
| f5_en_w4_novoc_nfe32 | f5tts-v1-base-335m | en | mixed | per_channel | mixed:model=4 | 32 | 200 | 3.956 | 0.035 | 0.023 | 0.979 | 197.891 | 0.082 | 5.160 | 3292.300 | large-v3 |
| f5_en_mixed_voc8rest4_nfe32 | f5tts-v1-base-335m | en | mixed | per_channel | mixed:model=4,vocoder=8 | 32 | 200 | 3.956 | 0.034 | 0.023 | 0.978 | 198.390 | 0.074 | 4.210 | 2938.100 | large-v3 |
| f5_en_w4a8sim_pchannel_voc8rest4_nfe32 | f5tts-v1-base-335m | en | mixed | per_channel | mixed:model=4,vocoder=8 | 32 | 200 | 3.938 | 0.037 | 0.024 | 0.978 | 198.094 | 0.087 | 2.730 | 2940.300 | large-v3 |
| f5_en_a8sim_pchannel_all_nfe32 | f5tts-v1-base-335m | en | none | per_channel | all | 32 | 200 | 4.332 | 0.036 | 0.023 | 0.999 | 28.569 | 0.086 | 2.780 | 2959.600 | large-v3 |
| f5_en_a8sim_ptensor_all_nfe32 | f5tts-v1-base-335m | en | none | per_channel | all | 32 | 200 | 1.239 | 0.056 | 0.034 | 0.938 | 357.356 | 0.086 | 2.640 | 2964.000 | large-v3 |
| f5_en_fp32_all_nfe32 | f5tts-v1-base-335m | en | none | per_channel | all | 32 | 200 | 4.341 | 0.035 | 0.023 |  |  | 0.083 | 6.420 | 2974.500 | large-v3 |
| f5_en_fp32_all_nfe32_sb881 | f5tts-v1-base-335m | en | none | per_channel | all | 32 | 200 | 4.359 | 0.036 | 0.024 |  |  | 0.077 | 4.190 | 2924.300 | large-v3 |
| f5_en_fp32_all_nfe32_sb882 | f5tts-v1-base-335m | en | none | per_channel | all | 32 | 200 | 4.364 | 0.033 | 0.024 |  |  | 0.074 | 3.380 | 3507.100 | large-v3 |
| f5_en_int8wo_nfe32 | f5tts-v1-base-335m | en | none | per_channel | all | 32 | 200 | 4.354 | 0.036 | 0.023 | 0.998 | 51.722 | 0.197 | 4.400 | 2928.400 | large-v3 |
| f5_en_w4_all_nfe32_g128 | f5tts-v1-base-335m | en | w4 | group:128 | all | 32 | 200 | 3.495 | 0.036 | 0.024 | 0.986 | 180.260 | 0.065 | 3.630 | 2936.700 | large-v3 |
| f5_en_w4_dit_nfe32_g128 | f5tts-v1-base-335m | en | w4 | group:128 | dit | 32 | 200 | 4.204 | 0.038 | 0.025 | 0.990 | 132.656 | 0.074 | 3.910 | 3609.900 | large-v3 |
| f5_en_w4_vocoder_gptq_g128_nfe32 | f5tts-v1-base-335m | en | w4 | group:128 | vocoder | 32 | 200 | 4.274 | 0.037 | 0.023 | 0.997 | 69.812 | 0.054 | 3.120 | 3107.600 | large-v3 |
| f5_en_w4_vocoder_nfe32_g128 | f5tts-v1-base-335m | en | w4 | group:128 | vocoder | 32 | 200 | 3.864 | 0.036 | 0.023 | 0.991 | 97.383 | 0.073 | 4.130 | 3318.500 | large-v3 |
| f5_en_w4_vocoder_smooth_g128_nfe32 | f5tts-v1-base-335m | en | w4 | group:128 | vocoder | 32 | 200 | 4.121 | 0.036 | 0.023 | 0.993 | 94.193 | 0.056 | 3.160 | 3565.200 | large-v3 |
| f5_en_w4_all_nfe32_g128x2l | f5tts-v1-base-335m | en | w4 | group:128:2l | all | 32 | 200 | 3.513 | 0.037 | 0.024 | 0.985 | 181.716 | 0.110 | 4.980 | 2918.600 | large-v3 |
| f5_en_w4_all_nfe32_g256 | f5tts-v1-base-335m | en | w4 | group:256 | all | 32 | 200 | 3.345 | 0.038 | 0.023 | 0.976 | 200.433 | 0.088 | 6.730 | 3599.800 | large-v3 |
| f5_en_w4_all_nfe32_g32 | f5tts-v1-base-335m | en | w4 | group:32 | all | 32 | 200 | 3.934 | 0.038 | 0.024 | 0.988 | 156.368 | 0.093 | 4.710 | 2930.600 | large-v3 |
| f5_en_w4_all_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | all | 32 | 200 | 2.850 | 0.037 | 0.024 | 0.969 | 236.613 | 0.061 | 3.590 | 2940.900 | large-v3 |
| f5_en_w4_all_nfe32_sb881 | f5tts-v1-base-335m | en | w4 | per_channel | all | 32 | 200 | 2.872 | 0.040 | 0.028 | 0.971 | 230.947 | 0.079 | 4.720 | 2929.300 | large-v3 |
| f5_en_w4_all_nfe32_sb882 | f5tts-v1-base-335m | en | w4 | per_channel | all | 32 | 200 | 2.872 | 0.034 | 0.024 | 0.970 | 232.210 | 0.071 | 3.970 | 3286.700 | large-v3 |
| f5_en_w4_attn_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | attn | 32 | 200 | 4.291 | 0.038 | 0.024 | 0.991 | 127.671 | 0.066 | 3.210 | 2935.600 | large-v3 |
| f5_en_w4_dit_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | dit | 32 | 200 | 4.017 | 0.037 | 0.025 | 0.981 | 176.615 | 0.076 | 4.070 | 3614.000 | large-v3 |
| f5_en_w4_ffn_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | ffn | 32 | 200 | 4.212 | 0.035 | 0.022 | 0.988 | 139.853 | 0.072 | 4.100 | 3321.100 | large-v3 |
| f5_en_w4_textembed_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | text_embed | 32 | 200 | 4.360 | 0.037 | 0.022 | 0.997 | 72.368 | 0.071 | 3.970 | 2932.600 | large-v3 |
| f5_en_w4_vocoder_gptq_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | vocoder | 32 | 200 | 4.191 | 0.037 | 0.023 | 0.995 | 84.517 | 0.058 | 3.550 | 3106.100 | large-v3 |
| f5_en_w4_vocoder_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | vocoder | 32 | 200 | 3.398 | 0.035 | 0.023 | 0.990 | 124.875 | 0.073 | 4.290 | 2919.300 | large-v3 |
| f5_en_w4_vocoder_nfe32_sb881 | f5tts-v1-base-335m | en | w4 | per_channel | vocoder | 32 | 200 | 3.390 | 0.036 | 0.024 | 0.990 | 125.613 | 0.079 | 4.620 | 2935.600 | large-v3 |
| f5_en_w4_vocoder_nfe32_sb882 | f5tts-v1-base-335m | en | w4 | per_channel | vocoder | 32 | 200 | 3.421 | 0.034 | 0.023 | 0.990 | 125.103 | 0.071 | 3.860 | 3318.300 | large-v3 |
| f5_en_w4_vocoder_smooth_nfe32 | f5tts-v1-base-335m | en | w4 | per_channel | vocoder | 32 | 200 | 3.734 | 0.037 | 0.023 | 0.989 | 122.901 | 0.057 | 4.010 | 3569.300 | large-v3 |
| f5_en_w4_all_nfe32_ptensor | f5tts-v1-base-335m | en | w4 | per_tensor | all | 32 | 200 | 1.286 | 1.001 | 0.893 | 0.657 | 726.991 | 0.064 | 3.750 | 3546.400 | large-v3 |
| f5_en_w6_all_nfe32 | f5tts-v1-base-335m | en | w6 | per_channel | all | 32 | 200 | 4.319 | 0.039 | 0.025 | 0.996 | 76.986 | 0.070 | 4.040 | 3611.500 | large-v3 |
| f5_en_w8_all_nfe32 | f5tts-v1-base-335m | en | w8 | per_channel | all | 32 | 200 | 4.320 | 0.035 | 0.023 | 0.999 | 30.984 | 0.080 | 4.160 | 2932.800 | large-v3 |
| f5_en_fp32_all_nfe8 | f5tts-v1-base-335m | en | none | per_channel | all | 8 | 200 | 3.194 | 0.059 | 0.037 |  |  | 0.024 | 4.170 | 3322.100 | large-v3 |
| f5_smoke_fp32 | f5tts-v1-base-335m | en | none | per_channel | all | 8 | 2 | 3.717 | 0.028 | 0.007 |  |  | 1.015 | 4.060 | 3951.100 | large-v3 |
| f5_en_w4_all_nfe8 | f5tts-v1-base-335m | en | w4 | per_channel | all | 8 | 200 | 2.018 | 0.066 | 0.042 | 0.963 | 294.605 | 0.023 | 4.950 | 3243.300 | large-v3 |
| f5_smoke_w4attn | f5tts-v1-base-335m | en | w4 | per_channel | attn | 8 | 1 | 4.182 | 0.000 | 0.000 |  |  | 1.136 | 3.310 | 3955.300 | large-v3 |
| f5_smoke_w4voc | f5tts-v1-base-335m | en | w4 | per_channel | vocoder | 8 | 1 | 2.723 | 0.056 | 0.015 |  |  | 1.122 | 2.510 | 3956.700 | large-v3 |
| kokoro_en_a8sim_pchannel_all_r6k | kokoro-82m | en | a8sim | act:per_channel | all |  | 200 | 4.460 | 0.029 | 0.021 | 0.988 | 159.337 | 5.174 | 6.380 | 2968.100 | large-v3 |
| kokoro_en_a8sim_pchannel_decoder_r6k | kokoro-82m | en | a8sim | act:per_channel | decoder |  | 200 | 4.459 | 0.030 | 0.021 | 0.989 | 149.183 | 0.135 | 2.770 | 2833.900 | large-v3 |
| kokoro_en_w4a8sim_pchannel_all_g128_r6k | kokoro-82m | en | a8sim | act:per_channel+w4:group:128 | all |  | 200 | 4.397 | 0.029 | 0.022 | 0.969 | 215.249 | 3.091 | 2.380 | 2154.500 | large-v3 |
| kokoro_en_w8a8sim_pchannel_all_r6k | kokoro-82m | en | a8sim | act:per_channel+w8:per_channel | all |  | 200 | 4.455 | 0.029 | 0.022 | 0.988 | 161.522 | 3.436 | 2.270 | 2116.900 | large-v3 |
| kokoro_en_a8sim_ptensor_all_r6k | kokoro-82m | en | a8sim | act:per_tensor | all |  | 200 | 3.170 | 0.029 | 0.021 | 0.925 | 294.354 | 3.513 | 4.640 | 2895.800 | large-v3 |
| kokoro_en_a8sim_ptensor_decoder_r6k | kokoro-82m | en | a8sim | act:per_tensor | decoder |  | 200 | 3.170 | 0.029 | 0.021 | 0.926 | 287.251 | 3.384 | 5.480 | 2919.800 | large-v3 |
| kokoro_en_a8sim_ptensor_nodecoder_r6k | kokoro-82m | en | a8sim | act:per_tensor | nodecoder |  | 200 | 4.525 | 0.028 | 0.021 | 0.999 | 84.676 | 6.100 | 7.010 | 2908.700 | large-v3 |
| kokoro_en_w4a8sim_ptensor_all_g128_r6k | kokoro-82m | en | a8sim | act:per_tensor+w4:group:128 | all |  | 200 | 2.974 | 0.032 | 0.022 | 0.903 | 298.097 | 5.769 | 5.700 | 2107.100 | large-v3 |
| kokoro_en_w4a8sim_ptensor_nodecoder_g128_r6k | kokoro-82m | en | a8sim | act:per_tensor+w4:group:128 | nodecoder |  | 200 | 4.520 | 0.029 | 0.022 | 0.997 | 122.708 | 0.547 | 3.040 | 2147.400 | large-v3 |
| kokoro_en_w8a8sim_ptensor_all_r6k | kokoro-82m | en | a8sim | act:per_tensor+w8:per_channel | all |  | 200 | 3.180 | 0.031 | 0.022 | 0.926 | 294.269 | 3.555 | 5.290 | 2156.200 | large-v3 |
| kokoro_en_a8sim_ptoken_decoder_r6k | kokoro-82m | en | a8sim | act:per_token | decoder |  | 200 | 4.491 | 0.030 | 0.021 | 0.994 | 111.360 | 2.967 | 6.770 | 2787.900 | large-v3 |
| kokoro_en_dyn8_all | kokoro-82m | en | dyn8 |  | all |  | 200 | 4.525 | 0.028 | 0.021 | 0.998 | 89.660 | 0.068 | 2.010 | 2946.400 | large-v3 |
| kokoro_en_dyn8_nodecoder | kokoro-82m | en | dyn8 |  | nodecoder |  | 200 | 4.525 | 0.029 | 0.021 | 0.998 | 89.616 | 0.070 | 2.120 | 3652.800 | large-v3 |
| kokoro_en_fp32_all_r6k | kokoro-82m | en | none |  | all |  | 200 | 4.524 | 0.030 | 0.021 |  |  | 0.109 | 2.700 | 2850.300 | large-v3 |
| kokoro_en_fp32_all | kokoro-82m | en | none | per_channel | all |  | 200 | 4.523 | 0.030 | 0.021 |  |  | 0.064 | 2.010 | 3874.500 | large-v3 |
| kokoro_en_w4_all_g128 | kokoro-82m | en | w4 | group:128 | all |  | 200 | 4.519 | 0.029 | 0.022 | 0.997 | 121.182 | 0.065 | 1.990 | 3741.700 | large-v3 |
| kokoro_en_w4_all_g128_r6k | kokoro-82m | en | w4 | group:128 | all |  | 200 | 4.487 | 0.029 | 0.021 | 0.983 | 159.760 | 0.743 | 3.260 | 2105.300 | large-v3 |
| kokoro_en_w4_decoder_g128_r6k | kokoro-82m | en | w4 | group:128 | decoder |  | 200 | 4.491 | 0.029 | 0.021 | 0.985 | 109.956 | 0.638 | 6.450 | 2099.000 | large-v3 |
| kokoro_en_w4_nodecoder_g128_r6k | kokoro-82m | en | w4 | group:128 | nodecoder |  | 200 | 4.520 | 0.029 | 0.022 | 0.997 | 119.757 | 5.347 | 6.980 | 2103.700 | large-v3 |
| kokoro_en_w4_all_g128x2l_r6k | kokoro-82m | en | w4 | group:128:2l | all |  | 200 | 4.485 | 0.029 | 0.022 | 0.983 | 159.859 | 0.093 | 3.600 | 2125.400 | large-v3 |
| kokoro_en_w4_all | kokoro-82m | en | w4 | per_channel | all |  | 200 | 4.516 | 0.031 | 0.022 | 0.997 | 133.358 | 0.069 | 2.180 | 3058.800 | large-v3 |
| kokoro_en_w4_all_r6k | kokoro-82m | en | w4 | per_channel | all |  | 200 | 4.458 | 0.030 | 0.022 | 0.984 | 192.731 | 0.680 | 6.870 | 2044.900 | large-v3 |
| kokoro_en_w4_decoder_r6k | kokoro-82m | en | w4 | per_channel | decoder |  | 200 | 4.465 | 0.029 | 0.021 | 0.985 | 148.661 | 0.594 | 5.710 | 2113.400 | large-v3 |
| kokoro_en_w4_nodecoder_r6k | kokoro-82m | en | w4 | per_channel | nodecoder |  | 200 | 4.519 | 0.032 | 0.022 | 0.997 | 131.815 | 0.636 | 6.810 | 2059.100 | large-v3 |
| kokoro_en_w4_predictor_r6k | kokoro-82m | en | w4 | per_channel | predictor |  | 200 | 4.524 | 0.029 | 0.021 | 0.999 | 83.715 | 0.664 | 7.230 | 2127.900 | large-v3 |
| kokoro_en_w4_text_r6k | kokoro-82m | en | w4 | per_channel | text |  | 200 | 4.520 | 0.031 | 0.022 | 0.997 | 129.720 | 0.666 | 7.540 | 2090.000 | large-v3 |
| kokoro_en_w4_all_ptensor | kokoro-82m | en | w4 | per_tensor | all |  | 200 | 4.207 | 0.109 | 0.073 | 0.984 | 265.630 | 0.065 | 2.080 | 2916.200 | large-v3 |
| kokoro_en_w4_all_ptensor_r6k | kokoro-82m | en | w4 | per_tensor | all |  | 200 | 1.369 | 0.261 | 0.185 | 0.698 | 458.913 | 0.750 | 8.130 | 1958.200 | large-v3 |
| kokoro_en_w6_all | kokoro-82m | en | w6 | per_channel | all |  | 200 | 4.525 | 0.028 | 0.021 | 0.999 | 80.753 | 0.069 | 2.050 | 3369.500 | large-v3 |
| kokoro_en_w6_all_r6k | kokoro-82m | en | w6 | per_channel | all |  | 200 | 4.520 | 0.029 | 0.021 | 0.998 | 93.999 | 0.681 | 2.860 | 2114.100 | large-v3 |
| kokoro_en_w8_all | kokoro-82m | en | w8 | per_channel | all |  | 200 | 4.524 | 0.029 | 0.021 | 0.999 | 61.960 | 0.064 | 2.000 | 3538.100 | large-v3 |
| kokoro_en_w8_all_r6k | kokoro-82m | en | w8 | per_channel | all |  | 200 | 4.523 | 0.030 | 0.021 | 0.999 | 63.197 | 0.746 | 2.620 | 2082.100 | large-v3 |
| kokoro_en_w8_decoder_r6k | kokoro-82m | en | w8 | per_channel | decoder |  | 200 | 4.523 | 0.030 | 0.021 | 1.000 | 23.828 | 0.609 | 5.180 | 2113.200 | large-v3 |
| kyutai_en_mixed_dep8codec8 | kyutai-tts-1.6b-en_fr | en | mixed | per_channel | mixed:lm=4,heads=4,depformer=8,codec=8 |  | 200 | 3.669 | 0.041 | 0.026 | 0.966 | 406.570 | 0.442 | 5.040 | 4786.500 | large-v3 |
| kyutai_en_w4a8sim_pchannel_dep8codec8 | kyutai-tts-1.6b-en_fr | en | mixed | per_channel | mixed:lm=4,heads=4,depformer=8,codec=8 |  | 200 | 3.647 | 0.038 | 0.023 | 0.963 | 406.553 | 0.328 | 3.680 | 4788.400 | large-v3 |
| kyutai_en_mixed_nocodec4codec8 | kyutai-tts-1.6b-en_fr | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 1.250 | 1.260 | 0.974 | 0.746 | 615.967 | 0.439 | 5.370 | 4785.300 | large-v3 |
| kyutai_en_a8sim_pchannel_all | kyutai-tts-1.6b-en_fr | en | none | per_channel | all |  | 200 | 4.147 | 0.035 | 0.022 | 0.982 | 282.636 | 0.334 | 3.560 | 4788.500 | large-v3 |
| kyutai_en_a8sim_ptensor_all | kyutai-tts-1.6b-en_fr | en | none | per_channel | all |  | 200 | 1.244 | 1.262 | 0.974 | 0.649 | 536.747 | 0.331 | 3.500 | 4787.900 | large-v3 |
| kyutai_en_fp_all | kyutai-tts-1.6b-en_fr | en | none | per_channel | all |  | 200 | 4.233 | 0.034 | 0.022 |  |  | 0.452 | 5.440 | 4784.300 | large-v3 |
| kyutai_en_fp_all_sb881 | kyutai-tts-1.6b-en_fr | en | none | per_channel | all |  | 200 | 4.229 | 0.037 | 0.023 |  |  | 0.491 | 7.390 | 4781.200 | large-v3 |
| kyutai_en_int4wo | kyutai-tts-1.6b-en_fr | en | none | per_channel | all |  | 200 | 1.427 | 0.332 | 0.212 | 0.904 | 498.715 | 2.511 | 5.460 | 4784.600 | large-v3 |
| kyutai_en_int8wo | kyutai-tts-1.6b-en_fr | en | none | per_channel | all |  | 200 | 4.213 | 0.037 | 0.024 | 0.982 | 285.354 | 3.157 | 5.240 | 4786.100 | large-v3 |
| kyutai_en_w4_all_g128 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | all |  | 200 | 1.240 | 1.054 | 0.714 | 0.733 | 584.211 | 0.459 | 4.710 | 4780.600 | large-v3 |
| kyutai_en_w4_codec_g128 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | codec |  | 200 | 2.719 | 0.034 | 0.021 | 0.963 | 274.958 | 0.425 | 4.980 | 4785.200 | large-v3 |
| kyutai_en_w4_depformer_g128 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | depformer |  | 200 | 1.253 | 1.005 | 0.652 | 0.787 | 584.086 | 0.442 | 5.360 | 4785.400 | large-v3 |
| kyutai_en_w4_depformer_gptq_g128 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | depformer |  | 200 | 4.148 | 0.035 | 0.023 | 0.981 | 294.130 | 1.438 | 3.600 | 4788.200 | large-v3 |
| kyutai_en_w4_depformer_smooth_g128 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | depformer |  | 200 | 4.036 | 0.034 | 0.022 | 0.980 | 301.054 | 1.409 | 3.590 | 4787.600 | large-v3 |
| kyutai_en_w4_lm_g128 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | lm |  | 200 | 4.203 | 0.036 | 0.023 | 0.980 | 306.011 | 0.415 | 5.320 | 4786.700 | large-v3 |
| kyutai_en_w4_lm_g128_sb881 | kyutai-tts-1.6b-en_fr | en | w4 | group:128 | lm |  | 200 | 4.186 | 0.037 | 0.023 | 0.980 | 306.306 | 0.464 | 5.760 | 4783.900 | large-v3 |
| kyutai_en_w4_lm_g128x2l | kyutai-tts-1.6b-en_fr | en | w4 | group:128:2l | lm |  | 200 | 4.181 | 0.037 | 0.023 | 0.981 | 303.494 | 0.656 | 11.120 | 4776.000 | large-v3 |
| kyutai_en_w4_lm_g256 | kyutai-tts-1.6b-en_fr | en | w4 | group:256 | lm |  | 200 | 4.131 | 0.039 | 0.025 | 0.976 | 313.828 | 0.473 | 5.280 | 4786.100 | large-v3 |
| kyutai_en_w4_depformer_g32 | kyutai-tts-1.6b-en_fr | en | w4 | group:32 | depformer |  | 200 | 1.246 | 0.773 | 0.547 | 0.820 | 532.664 | 0.487 | 5.310 | 4785.300 | large-v3 |
| kyutai_en_w4_all | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | all |  | 200 | 1.270 | 1.114 | 0.919 | 0.623 | 602.997 | 0.456 | 11.550 | 4775.400 | large-v3 |
| kyutai_en_w4_codec | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | codec |  | 200 | 1.590 | 0.036 | 0.022 | 0.927 | 354.494 | 0.462 | 4.300 | 4783.800 | large-v3 |
| kyutai_en_w4_depformer | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | depformer |  | 200 | 1.247 | 1.140 | 0.913 | 0.763 | 660.728 | 0.478 | 5.230 | 4787.700 | large-v3 |
| kyutai_en_w4_depformer_gptq | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | depformer |  | 200 | 3.945 | 0.038 | 0.025 | 0.980 | 307.992 | 1.444 | 3.810 | 4786.800 | large-v3 |
| kyutai_en_w4_depformer_smooth | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | depformer |  | 200 | 2.415 | 0.132 | 0.094 | 0.966 | 408.783 | 1.536 | 3.770 | 4788.300 | large-v3 |
| kyutai_en_w4_heads | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | heads |  | 200 | 4.199 | 0.038 | 0.024 | 0.982 | 297.503 | 0.347 | 5.200 | 4786.200 | large-v3 |
| kyutai_en_w4_lm | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | lm |  | 200 | 3.753 | 0.038 | 0.024 | 0.967 | 407.871 | 0.447 | 4.350 | 4781.200 | large-v3 |
| kyutai_en_w4_lm_sb881 | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | lm |  | 200 | 3.767 | 0.038 | 0.025 | 0.968 | 404.666 | 0.460 | 5.440 | 4785.400 | large-v3 |
| kyutai_en_w4_nocodec | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | nocodec |  | 200 | 1.247 | 1.249 | 0.963 | 0.762 | 615.340 | 0.458 | 5.120 | 4782.100 | large-v3 |
| kyutai_en_w4_nodepformer | kyutai-tts-1.6b-en_fr | en | w4 | per_channel | nodepformer |  | 200 | 1.381 | 0.046 | 0.029 | 0.899 | 442.229 | 0.258 | 5.120 | 4787.300 | large-v3 |
| kyutai_en_w4_all_ptensor | kyutai-tts-1.6b-en_fr | en | w4 | per_tensor | all |  | 200 | 1.387 | 0.995 | 0.925 | 0.437 | 809.253 | 0.458 | 4.660 | 4786.400 | large-v3 |
| kyutai_en_w6_all | kyutai-tts-1.6b-en_fr | en | w6 | per_channel | all |  | 200 | 2.488 | 0.057 | 0.037 | 0.930 | 388.419 | 0.448 | 5.440 | 4787.200 | large-v3 |
| kyutai_en_w6_codec | kyutai-tts-1.6b-en_fr | en | w6 | per_channel | codec |  | 200 | 3.933 | 0.033 | 0.021 | 0.993 | 132.760 | 0.339 | 4.990 | 4786.500 | large-v3 |
| kyutai_en_w6_depformer | kyutai-tts-1.6b-en_fr | en | w6 | per_channel | depformer |  | 200 | 2.849 | 0.048 | 0.032 | 0.953 | 368.484 | 0.441 | 5.190 | 4785.600 | large-v3 |
| kyutai_en_w8_all | kyutai-tts-1.6b-en_fr | en | w8 | per_channel | all |  | 200 | 4.189 | 0.035 | 0.023 | 0.981 | 287.574 | 0.460 | 11.240 | 4776.000 | large-v3 |
| kyutai_en_w8_depformer | kyutai-tts-1.6b-en_fr | en | w8 | per_channel | depformer |  | 200 | 4.210 | 0.036 | 0.024 | 0.981 | 283.610 | 0.401 | 5.310 | 4785.100 | large-v3 |
| mms_en_mixed_dec8rest4 | mms-tts-en | en | mixed | per_channel | mixed:decoder=8,rest=4 |  | 200 | 4.009 | 0.120 | 0.061 | 0.980 | 229.111 | 0.015 | 4.730 | 2667.300 | large-v3 |
| mms_en_w4a8sim_pchannel_dec8rest4 | mms-tts-en | en | mixed | per_channel | mixed:decoder=8,rest=4 |  | 200 | 3.929 | 0.114 | 0.059 | 0.978 | 234.681 | 0.009 | 1.630 | 2668.100 | large-v3 |
| mms_en_a8sim_pchannel_all | mms-tts-en | en | none | per_channel | all |  | 200 | 4.053 | 0.092 | 0.045 | 0.995 | 101.416 | 0.008 | 1.690 | 2656.800 | large-v3 |
| mms_en_a8sim_ptensor_all | mms-tts-en | en | none | per_channel | all |  | 200 | 3.863 | 0.088 | 0.042 | 0.990 | 166.671 | 0.008 | 1.610 | 2673.000 | large-v3 |
| mms_en_fp32_all | mms-tts-en | en | none | per_channel | all |  | 200 | 4.147 | 0.099 | 0.048 |  |  | 0.009 | 1.780 | 2666.100 | large-v3 |
| mms_en_fp32_all_sb881 | mms-tts-en | en | none | per_channel | all |  | 200 | 4.140 | 0.092 | 0.044 |  |  | 0.016 | 2.360 | 2651.700 | large-v3 |
| mms_en_fp32_all_sb882 | mms-tts-en | en | none | per_channel | all |  | 200 | 4.140 | 0.101 | 0.048 |  |  | 0.011 | 2.000 | 2653.100 | large-v3 |
| mms_en_w4_all_g128 | mms-tts-en | en | w4 | group:128 | all |  | 200 | 3.971 | 0.103 | 0.050 | 0.985 | 219.094 | 0.011 | 1.820 | 2652.500 | large-v3 |
| mms_en_w4_decoder_g128 | mms-tts-en | en | w4 | group:128 | decoder |  | 200 | 4.065 | 0.096 | 0.048 | 0.997 | 90.360 | 0.014 | 2.390 | 2661.800 | large-v3 |
| mms_en_w4_all_g128x2l | mms-tts-en | en | w4 | group:128:2l | all |  | 200 | 3.974 | 0.100 | 0.049 | 0.986 | 219.114 | 0.013 | 2.830 | 2673.400 | large-v3 |
| mms_en_w4_all | mms-tts-en | en | w4 | per_channel | all |  | 200 | 3.798 | 0.122 | 0.063 | 0.977 | 256.829 | 0.016 | 2.840 | 2661.400 | large-v3 |
| mms_en_w4_all_sb881 | mms-tts-en | en | w4 | per_channel | all |  | 200 | 3.797 | 0.110 | 0.055 | 0.977 | 256.407 | 0.018 | 2.280 | 2660.900 | large-v3 |
| mms_en_w4_all_sb882 | mms-tts-en | en | w4 | per_channel | all |  | 200 | 3.781 | 0.099 | 0.051 | 0.977 | 255.774 | 0.012 | 1.980 | 2668.000 | large-v3 |
| mms_en_w4_decoder | mms-tts-en | en | w4 | per_channel | decoder |  | 200 | 3.947 | 0.096 | 0.048 | 0.995 | 134.504 | 0.010 | 2.080 | 2660.900 | large-v3 |
| mms_en_w4_decoder_sb881 | mms-tts-en | en | w4 | per_channel | decoder |  | 200 | 3.945 | 0.090 | 0.043 | 0.995 | 134.111 | 0.017 | 2.370 | 2652.100 | large-v3 |
| mms_en_w4_decoder_sb882 | mms-tts-en | en | w4 | per_channel | decoder |  | 200 | 3.938 | 0.093 | 0.045 | 0.995 | 134.855 | 0.012 | 2.040 | 2649.300 | large-v3 |
| mms_en_w4_duration | mms-tts-en | en | w4 | per_channel | duration |  | 200 | 4.110 | 0.090 | 0.043 | 0.993 | 156.426 | 0.014 | 4.790 | 2663.100 | large-v3 |
| mms_en_w4_flow | mms-tts-en | en | w4 | per_channel | flow |  | 200 | 4.146 | 0.097 | 0.048 | 0.998 | 59.377 | 0.010 | 1.910 | 2666.800 | large-v3 |
| mms_en_w4_nodecoder | mms-tts-en | en | w4 | per_channel | nodecoder |  | 200 | 4.009 | 0.122 | 0.063 | 0.980 | 229.046 | 0.011 | 4.330 | 2670.400 | large-v3 |
| mms_en_w4_text_encoder | mms-tts-en | en | w4 | per_channel | text_encoder |  | 200 | 4.044 | 0.106 | 0.055 | 0.982 | 213.775 | 0.013 | 3.570 | 2665.000 | large-v3 |
| mms_en_w4_all_ptensor | mms-tts-en | en | w4 | per_tensor | all |  | 200 | 1.235 | 0.545 | 0.336 | 0.899 | 521.742 | 0.012 | 3.810 | 2676.900 | large-v3 |
| mms_en_w6_all | mms-tts-en | en | w6 | per_channel | all |  | 200 | 4.093 | 0.094 | 0.047 | 0.994 | 137.939 | 0.012 | 4.400 | 2673.600 | large-v3 |
| mms_en_w8_all | mms-tts-en | en | w8 | per_channel | all |  | 200 | 4.137 | 0.092 | 0.046 | 0.997 | 89.392 | 0.011 | 4.020 | 2656.800 | large-v3 |
| mms_ko_mixed_dec8rest4 | mms-tts-ko | ko | mixed | per_channel | mixed:decoder=8,rest=4 |  | 200 | 3.150 | 0.361 | 0.179 | 0.980 | 231.022 | 0.015 | 2.310 | 2713.400 | large-v3 |
| mms_ko_fp32_all | mms-tts-ko | ko | none | per_channel | all |  | 200 | 3.303 | 0.277 | 0.126 |  |  | 0.012 | 2.380 | 2729.800 | large-v3 |
| mms_ko_w4_all_g128 | mms-tts-ko | ko | w4 | group:128 | all |  | 200 | 3.053 | 0.343 | 0.165 | 0.980 | 225.695 | 0.011 | 4.360 | 2707.800 | large-v3 |
| mms_ko_w4_decoder_g128 | mms-tts-ko | ko | w4 | group:128 | decoder |  | 200 | 3.213 | 0.278 | 0.128 | 0.995 | 86.732 | 0.009 | 1.900 | 2730.500 | large-v3 |
| mms_ko_w4_all | mms-tts-ko | ko | w4 | per_channel | all |  | 200 | 2.963 | 0.360 | 0.177 | 0.976 | 257.856 | 0.010 | 3.770 | 2709.600 | large-v3 |
| mms_ko_w4_decoder | mms-tts-ko | ko | w4 | per_channel | decoder |  | 200 | 3.108 | 0.266 | 0.125 | 0.991 | 121.728 | 0.009 | 3.950 | 2728.600 | large-v3 |
| mms_ko_w4_duration | mms-tts-ko | ko | w4 | per_channel | duration |  | 200 | 3.244 | 0.281 | 0.131 | 0.992 | 156.521 | 0.013 | 2.190 | 2711.500 | large-v3 |
| mms_ko_w4_flow | mms-tts-ko | ko | w4 | per_channel | flow |  | 200 | 3.292 | 0.271 | 0.123 | 0.999 | 42.373 | 0.009 | 4.190 | 2731.200 | large-v3 |
| mms_ko_w4_nodecoder | mms-tts-ko | ko | w4 | per_channel | nodecoder |  | 200 | 3.151 | 0.364 | 0.180 | 0.980 | 230.920 | 0.015 | 1.990 | 2713.600 | large-v3 |
| mms_ko_w4_text_encoder | mms-tts-ko | ko | w4 | per_channel | text_encoder |  | 200 | 3.227 | 0.331 | 0.163 | 0.983 | 214.128 | 0.012 | 2.830 | 2708.400 | large-v3 |
| mms_ko_w4_all_ptensor | mms-tts-ko | ko | w4 | per_tensor | all |  | 200 | 1.471 | 1.000 | 0.956 | 0.457 | 625.535 | 0.013 | 2.490 | 2726.000 | large-v3 |
| mms_ko_w6_all | mms-tts-ko | ko | w6 | per_channel | all |  | 200 | 3.318 | 0.280 | 0.128 | 0.993 | 124.544 | 0.012 | 2.450 | 2733.800 | large-v3 |
| mms_ko_w8_all | mms-tts-ko | ko | w8 | per_channel | all |  | 200 | 3.311 | 0.281 | 0.126 | 0.996 | 79.339 | 0.011 | 2.040 | 2725.600 | large-v3 |
| omnivoice_en_fp16_all_nfe16 | omnivoice-0.6b | en | none | per_channel | all | 16 | 200 | 4.348 | 0.036 | 0.024 | 0.898 | 382.010 | 0.367 | 2.840 | 4462.900 | large-v3 |
| omnivoice_en_w4_all_nfe16 | omnivoice-0.6b | en | w4 | per_channel | all | 16 | 200 | 2.368 | 0.061 | 0.031 | 0.770 | 512.057 | 0.362 | 3.450 | 5337.300 | large-v3 |
| omnivoice_en_w8_all_nfe16 | omnivoice-0.6b | en | w8 | per_channel | all | 16 | 200 | 4.315 | 0.050 | 0.032 | 0.943 | 325.397 | 0.381 | 3.120 | 5165.100 | large-v3 |
| omnivoice_en_a8sim_pchannel_all_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_channel | all | 32 | 200 | 4.355 | 0.030 | 0.021 | 0.926 | 305.713 | 0.247 | 2.220 | 3534.200 | large-v3 |
| omnivoice_en_a8sim_pchannel_codec_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_channel | codec | 32 | 200 | 4.345 | 0.030 | 0.021 | 0.996 | 79.429 | 0.138 | 2.180 | 3533.400 | large-v3 |
| omnivoice_en_w4a8sim_pchannel_all_g128_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_channel+mixed[lm=4,head=8]:group:128 | mixed:lm=4,head=8 | 32 | 200 | 4.221 | 0.035 | 0.024 | 0.868 | 409.496 | 0.264 | 2.210 | 3533.300 | large-v3 |
| omnivoice_en_w4a8sim_pchannel_all_g128_nfe32_cuda_sb881 | omnivoice-0.6b | en | a8sim | act:per_channel+mixed[lm=4,head=8]:group:128 | mixed:lm=4,head=8 | 32 | 200 | 4.229 | 0.030 | 0.022 | 0.867 | 416.017 | 0.159 | 1.660 | 3532.200 | large-v3 |
| omnivoice_en_w4a8sim_pchannel_all_g128_nfe32_cuda_sb882 | omnivoice-0.6b | en | a8sim | act:per_channel+mixed[lm=4,head=8]:group:128 | mixed:lm=4,head=8 | 32 | 200 | 4.254 | 0.030 | 0.021 | 0.880 | 403.668 | 0.144 | 1.770 | 3532.200 | large-v3 |
| omnivoice_en_w8a8sim_pchannel_all_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_channel+w8:per_channel | all | 32 | 200 | 4.334 | 0.027 | 0.021 | 0.922 | 329.015 | 0.260 | 2.240 | 3525.800 | large-v3 |
| omnivoice_en_a8sim_ptensor_all_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor | all | 32 | 200 | 1.252 | 0.696 | 0.456 | 0.722 | 632.697 | 0.242 | 2.170 | 3532.900 | large-v3 |
| omnivoice_en_a8sim_ptensor_codec_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor | codec | 32 | 200 | 4.260 | 0.032 | 0.022 | 0.992 | 159.989 | 0.137 | 2.900 | 3527.300 | large-v3 |
| omnivoice_en_a8sim_ptensor_head_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor | head | 32 | 200 | 2.004 | 0.044 | 0.030 | 0.731 | 535.902 | 0.126 | 2.200 | 3538.900 | large-v3 |
| omnivoice_en_a8sim_ptensor_lm_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor | lm | 32 | 200 | 3.447 | 0.038 | 0.025 | 0.847 | 476.420 | 0.248 | 2.150 | 3531.800 | large-v3 |
| omnivoice_en_a8sim_ptensor_proj_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor | proj | 32 | 200 | 2.094 | 0.044 | 0.030 | 0.744 | 562.579 | 0.146 | 8.970 | 3527.100 | large-v3 |
| omnivoice_en_w4a8sim_ptensor_all_g128_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor+mixed[lm=4,head=8]:group:128 | mixed:lm=4,head=8 | 32 | 200 | 1.262 | 1.121 | 0.810 | 0.693 | 663.693 | 0.224 | 2.170 | 3532.000 | large-v3 |
| omnivoice_en_w8a8sim_ptensor_all_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_tensor+w8:per_channel | all | 32 | 200 | 1.247 | 0.514 | 0.346 | 0.713 | 633.035 | 0.239 | 2.240 | 3533.100 | large-v3 |
| omnivoice_en_a8sim_ptoken_codec_nfe32_cuda | omnivoice-0.6b | en | a8sim | act:per_token | codec | 32 | 200 | 4.392 | 0.029 | 0.020 | 1.000 | 31.746 | 0.140 | 2.270 | 3533.500 | large-v3 |
| omnivoice_en_awq_w4g128_nfe32_cuda | omnivoice-0.6b | en | calibrated | per_channel | all | 32 | 200 | 4.299 | 0.033 | 0.022 | 0.861 | 417.884 | 0.127 | 2.670 | 3880.400 | large-v3 |
| omnivoice_en_gptq_w4g128_nfe32_cuda | omnivoice-0.6b | en | calibrated | per_channel | all | 32 | 200 | 4.370 | 0.032 | 0.021 | 0.920 | 343.692 | 0.132 | 2.210 | 3890.200 | large-v3 |
| omnivoice_en_mixed_lm4head8_g128_nfe32_cuda | omnivoice-0.6b | en | mixed | group:128 | mixed:lm=4,head=8 | 32 | 200 | 4.291 | 0.058 | 0.027 | 0.871 | 417.058 | 0.132 | 2.330 | 3532.000 | large-v3 |
| omnivoice_en_mixed_lm4head8_nfe32 | omnivoice-0.6b | en | mixed | per_channel | mixed:lm=4,head=8 | 32 | 200 | 4.134 | 0.032 | 0.021 | 0.828 | 454.796 | 0.678 | 2.700 | 6003.800 | large-v3 |
| omnivoice_en_w4_nocodec_nfe32_cuda | omnivoice-0.6b | en | mixed | per_channel | mixed:lm=4,proj=4 | 32 | 200 | 3.470 | 0.033 | 0.023 | 0.774 | 515.336 | 0.128 | 2.490 | 3534.600 | large-v3 |
| omnivoice_en_bf16_all_nfe32_cuda | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.409 | 0.029 | 0.022 | 0.918 | 340.184 | 0.151 | 2.650 | 3528.100 | large-v3 |
| omnivoice_en_fp16_all_nfe32 | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.398 | 0.032 | 0.023 |  |  | 3.169 | 3.780 | 3197.800 | large-v3 |
| omnivoice_en_fp16_all_nfe32_cuda | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.399 | 0.030 | 0.021 |  |  | 0.120 | 2.180 | 3527.100 | large-v3 |
| omnivoice_en_fp16_all_nfe32_cuda_sb881 | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.378 | 0.037 | 0.024 |  |  | 0.111 | 1.850 | 3530.100 | large-v3 |
| omnivoice_en_fp16_all_nfe32_cuda_sb882 | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.395 | 0.034 | 0.021 |  |  | 0.111 | 1.990 | 3530.800 | large-v3 |
| omnivoice_en_int4wo_lm_nfe32_cuda | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.261 | 0.033 | 0.022 | 0.881 | 396.806 | 0.100 | 1.670 | 3532.500 | large-v3 |
| omnivoice_en_int4wo_lm_nfe32_cuda_sb881 | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.269 | 0.032 | 0.021 | 0.882 | 403.826 | 0.124 | 1.730 | 3539.800 | large-v3 |
| omnivoice_en_int4wo_lm_nfe32_cuda_sb882 | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.264 | 0.029 | 0.020 | 0.880 | 401.288 | 0.127 | 1.770 | 3536.700 | large-v3 |
| omnivoice_en_int8dyn_lm_nfe32_cuda | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.376 | 0.035 | 0.024 | 0.909 | 360.237 | 1.822 | 2.580 | 3525.400 | large-v3 |
| omnivoice_en_int8wo_lm_nfe32_cuda | omnivoice-0.6b | en | none | per_channel | all | 32 | 200 | 4.403 | 0.027 | 0.019 | 0.916 | 337.967 | 0.202 | 2.570 | 3527.900 | large-v3 |
| omnivoice_en_w4_all_nfe32_g128 | omnivoice-0.6b | en | w4 | group:128 | all | 32 | 200 | 3.761 | 0.037 | 0.026 | 0.833 | 481.948 | 0.662 | 2.720 | 6222.500 | large-v3 |
| omnivoice_en_w4g128_all_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128 | all | 32 | 200 | 3.644 | 0.033 | 0.022 | 0.815 | 489.925 | 0.097 | 2.050 | 3530.200 | large-v3 |
| omnivoice_en_w4g128_all_nfe32_cuda_sb881 | omnivoice-0.6b | en | w4 | group:128 | all | 32 | 200 | 3.625 | 0.041 | 0.028 | 0.833 | 494.832 | 0.110 | 1.990 | 3534.700 | large-v3 |
| omnivoice_en_w4g128_all_nfe32_cuda_sb882 | omnivoice-0.6b | en | w4 | group:128 | all | 32 | 200 | 3.660 | 0.038 | 0.026 | 0.830 | 484.833 | 0.111 | 1.890 | 3534.200 | large-v3 |
| omnivoice_en_w4g128_codec_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128 | codec | 32 | 200 | 4.284 | 0.030 | 0.020 | 0.994 | 159.202 | 0.147 | 2.140 | 3537.100 | large-v3 |
| omnivoice_en_w4g128_head_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128 | head | 32 | 200 | 4.005 | 0.032 | 0.022 | 0.843 | 456.152 | 0.107 | 2.240 | 3528.200 | large-v3 |
| omnivoice_en_w4g128_lm_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128 | lm | 32 | 200 | 4.306 | 0.034 | 0.022 | 0.866 | 424.487 | 0.123 | 2.360 | 3540.800 | large-v3 |
| omnivoice_en_w4g128_proj_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128 | proj | 32 | 200 | 4.214 | 0.033 | 0.023 | 0.847 | 453.378 | 0.150 | 2.260 | 3534.700 | large-v3 |
| omnivoice_en_w4g128x2l_all_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128:2l | all | 32 | 200 | 3.606 | 0.035 | 0.024 | 0.815 | 492.708 | 0.130 | 3.820 | 3529.000 | large-v3 |
| omnivoice_en_w4g128x2l_lm_nfe32_cuda | omnivoice-0.6b | en | w4 | group:128:2l | lm | 32 | 200 | 4.318 | 0.037 | 0.024 | 0.872 | 415.692 | 0.149 | 2.640 | 3528.300 | large-v3 |
| omnivoice_en_w4g256_all_nfe32_cuda | omnivoice-0.6b | en | w4 | group:256 | all | 32 | 200 | 3.567 | 0.037 | 0.024 | 0.815 | 508.048 | 0.139 | 2.630 | 3528.800 | large-v3 |
| omnivoice_en_w4g32_all_nfe32_cuda | omnivoice-0.6b | en | w4 | group:32 | all | 32 | 200 | 4.064 | 0.032 | 0.021 | 0.843 | 467.140 | 0.129 | 5.690 | 3526.300 | large-v3 |
| omnivoice_en_w4g64_all_nfe32_cuda | omnivoice-0.6b | en | w4 | group:64 | all | 32 | 200 | 4.007 | 0.034 | 0.022 | 0.829 | 473.437 | 0.139 | 3.450 | 3529.200 | large-v3 |
| omnivoice_en_w4_all_nfe32 | omnivoice-0.6b | en | w4 | per_channel | all | 32 | 200 | 2.561 | 0.038 | 0.024 | 0.773 | 501.559 | 0.642 | 2.650 | 6107.300 | large-v3 |
| omnivoice_en_w4_all_nfe32_cuda | omnivoice-0.6b | en | w4 | per_channel | all | 32 | 200 | 2.530 | 0.034 | 0.023 | 0.758 | 509.368 | 0.106 | 1.770 | 3528.600 | large-v3 |
| omnivoice_en_w4_all_nfe32_cuda_sb881 | omnivoice-0.6b | en | w4 | per_channel | all | 32 | 200 | 2.497 | 0.038 | 0.025 | 0.762 | 507.632 | 0.110 | 1.900 | 3531.300 | large-v3 |
| omnivoice_en_w4_all_nfe32_cuda_sb882 | omnivoice-0.6b | en | w4 | per_channel | all | 32 | 200 | 2.606 | 0.042 | 0.030 | 0.771 | 502.283 | 0.114 | 1.780 | 3531.600 | large-v3 |
| omnivoice_en_w4_codec_nfe32_cuda | omnivoice-0.6b | en | w4 | per_channel | codec | 32 | 200 | 3.723 | 0.028 | 0.019 | 0.985 | 231.455 | 0.158 | 2.960 | 3532.600 | large-v3 |
| omnivoice_en_w4_codec_nfe32_cuda_sb881 | omnivoice-0.6b | en | w4 | per_channel | codec | 32 | 200 | 3.685 | 0.038 | 0.026 | 0.985 | 231.279 | 0.124 | 7.970 | 3526.900 | large-v3 |
| omnivoice_en_w4_codec_nfe32_cuda_sb882 | omnivoice-0.6b | en | w4 | per_channel | codec | 32 | 200 | 3.688 | 0.035 | 0.022 | 0.984 | 231.854 | 0.154 | 3.070 | 3527.000 | large-v3 |
| omnivoice_en_w4_head_nfe32 | omnivoice-0.6b | en | w4 | per_channel | head | 32 | 200 | 3.355 | 0.033 | 0.023 | 0.823 | 460.077 | 0.661 | 2.800 | 5883.800 | large-v3 |
| omnivoice_en_w4_head_nfe32_cuda | omnivoice-0.6b | en | w4 | per_channel | head | 32 | 200 | 3.409 | 0.032 | 0.022 | 0.825 | 457.567 | 0.123 | 2.220 | 3528.600 | large-v3 |
| omnivoice_en_w4_lm_nfe32 | omnivoice-0.6b | en | w4 | per_channel | lm | 32 | 200 | 4.112 | 0.036 | 0.023 | 0.824 | 461.031 | 0.675 | 2.800 | 5774.500 | large-v3 |
| omnivoice_en_w4_lm_nfe32_cuda | omnivoice-0.6b | en | w4 | per_channel | lm | 32 | 200 | 4.123 | 0.030 | 0.021 | 0.825 | 455.939 | 0.131 | 2.390 | 3532.200 | large-v3 |
| omnivoice_en_w4_proj_nfe32_cuda | omnivoice-0.6b | en | w4 | per_channel | proj | 32 | 200 | 4.226 | 0.033 | 0.022 | 0.838 | 443.580 | 0.156 | 2.450 | 3530.000 | large-v3 |
| omnivoice_en_w4_proj_nfe32_cuda_sb881 | omnivoice-0.6b | en | w4 | per_channel | proj | 32 | 200 | 4.148 | 0.031 | 0.022 | 0.838 | 443.584 | 0.140 | 2.330 | 3534.300 | large-v3 |
| omnivoice_en_w4_proj_nfe32_cuda_sb882 | omnivoice-0.6b | en | w4 | per_channel | proj | 32 | 200 | 4.230 | 0.032 | 0.024 | 0.842 | 444.628 | 0.125 | 4.490 | 3539.100 | large-v3 |
| omnivoice_en_w4_all_nfe32_ptensor | omnivoice-0.6b | en | w4 | per_tensor | all | 32 | 200 | 1.363 | 1.021 | 0.879 | 0.569 | 690.980 | 0.614 | 2.440 | 5945.400 | large-v3 |
| omnivoice_en_w4smooth025_head_nfe32_cuda | omnivoice-0.6b | en | w4smooth | per_channel | head | 32 | 200 | 3.760 | 0.030 | 0.021 | 0.859 | 420.843 | 0.135 | 2.220 | 3532.200 | large-v3 |
| omnivoice_en_w4smooth05_head_nfe32_cuda | omnivoice-0.6b | en | w4smooth | per_channel | head | 32 | 200 | 3.695 | 0.031 | 0.021 | 0.869 | 421.115 | 0.140 | 2.390 | 3531.800 | large-v3 |
| omnivoice_en_w4smooth075_head_nfe32_cuda | omnivoice-0.6b | en | w4smooth | per_channel | head | 32 | 200 | 2.038 | 0.032 | 0.021 | 0.809 | 474.812 | 0.145 | 2.420 | 3540.300 | large-v3 |
| omnivoice_en_w6_all_nfe32 | omnivoice-0.6b | en | w6 | per_channel | all | 32 | 200 | 4.369 | 0.034 | 0.023 | 0.883 | 395.897 | 0.672 | 2.550 | 6060.500 | large-v3 |
| omnivoice_en_w8_all_nfe32 | omnivoice-0.6b | en | w8 | per_channel | all | 32 | 200 | 4.385 | 0.031 | 0.021 | 0.934 | 322.957 | 3.139 | 3.040 | 3198.200 | large-v3 |
| omnivoice_en_w8_all_nfe32_cuda | omnivoice-0.6b | en | w8 | per_channel | all | 32 | 200 | 4.391 | 0.028 | 0.020 | 0.918 | 333.527 | 0.154 | 2.160 | 3529.800 | large-v3 |
| omnivoice_en_fp16_all_nfe4 | omnivoice-0.6b | en | none | per_channel | all | 4 | 200 | 3.453 | 0.065 | 0.044 | 0.838 | 519.379 | 0.128 | 2.830 | 3618.500 | large-v3 |
| omnivoice_en_w4_all_nfe4 | omnivoice-0.6b | en | w4 | per_channel | all | 4 | 200 | 1.461 | 0.310 | 0.246 | 0.778 | 655.961 | 0.119 | 2.870 | 4701.700 | large-v3 |
| omnivoice_en_w8_all_nfe4 | omnivoice-0.6b | en | w8 | per_channel | all | 4 | 200 | 3.398 | 0.064 | 0.043 | 0.938 | 420.054 | 0.127 | 2.940 | 4532.800 | large-v3 |
| omnivoice_en_bf16c_all_nfe8_cuda | omnivoice-0.6b | en | none | per_channel | all | 8 | 200 | 4.151 | 0.037 | 0.026 | 0.923 | 373.925 | 0.104 | 2.500 | 3529.600 | large-v3 |
| omnivoice_en_fp16_all_nfe8 | omnivoice-0.6b | en | none | per_channel | all | 8 | 200 | 4.100 | 0.039 | 0.026 | 0.879 | 433.033 | 0.209 | 3.830 | 3826.300 | large-v3 |
| omnivoice_en_fp16_all_nfe8_cuda | omnivoice-0.6b | en | none | per_channel | all | 8 | 200 | 4.140 | 0.033 | 0.022 |  |  | 0.046 | 2.470 | 3527.700 | large-v3 |
| omnivoice_en_fp16c_all_nfe8_cuda | omnivoice-0.6b | en | none | per_channel | all | 8 | 200 | 4.139 | 0.037 | 0.023 | 0.971 | 267.164 | 0.103 | 2.510 | 3526.600 | large-v3 |
| omnivoice_en_int4wo_lm_nfe8_cuda | omnivoice-0.6b | en | none | per_channel | all | 8 | 200 | 3.806 | 0.039 | 0.029 | 0.889 | 433.322 | 0.090 | 2.250 | 3534.300 | large-v3 |
| omnivoice_en_int8dync_lm_nfe8_cuda | omnivoice-0.6b | en | none | per_channel | all | 8 | 200 | 4.143 | 0.035 | 0.024 | 0.910 | 394.127 | 0.299 | 2.430 | 3526.700 | large-v3 |
| omnivoice_en_w4_all_nfe8 | omnivoice-0.6b | en | w4 | per_channel | all | 8 | 200 | 1.917 | 0.067 | 0.044 | 0.779 | 560.533 | 0.198 | 2.930 | 4681.500 | large-v3 |
| omnivoice_en_w8_all_nfe8 | omnivoice-0.6b | en | w8 | per_channel | all | 8 | 200 | 4.087 | 0.036 | 0.024 | 0.934 | 367.902 | 0.209 | 2.900 | 4875.600 | large-v3 |
| omnivoice_ko_a8sim_pchannel_codec_nfe32_cuda | omnivoice-0.6b | ko | a8sim | act:per_channel | codec | 32 | 200 | 3.715 | 0.132 | 0.050 | 0.995 | 72.862 | 0.131 | 2.210 | 3533.900 | large-v3 |
| omnivoice_ko_w4a8sim_pchannel_all_g128_nfe32_cuda | omnivoice-0.6b | ko | a8sim | act:per_channel+mixed[lm=4,head=8]:group:128 | mixed:lm=4,head=8 | 32 | 200 | 3.575 | 0.135 | 0.052 | 0.921 | 336.720 | 0.245 | 2.260 | 3535.600 | large-v3 |
| omnivoice_ko_a8sim_ptensor_codec_nfe32_cuda | omnivoice-0.6b | ko | a8sim | act:per_tensor | codec | 32 | 200 | 3.604 | 0.128 | 0.048 | 0.990 | 162.241 | 0.124 | 2.300 | 3532.400 | large-v3 |
| omnivoice_ko_awq_w4g128_nfe32_cuda | omnivoice-0.6b | ko | calibrated | per_channel | all | 32 | 200 | 3.667 | 0.128 | 0.051 | 0.909 | 360.726 | 0.124 | 2.420 | 3884.100 | large-v3 |
| omnivoice_ko_gptq_w4g128_nfe32_cuda | omnivoice-0.6b | ko | calibrated | per_channel | all | 32 | 200 | 3.816 | 0.133 | 0.055 | 0.949 | 292.366 | 0.118 | 2.600 | 3882.400 | large-v3 |
| omnivoice_ko_mixed_lm4head8_g128_nfe32_cuda | omnivoice-0.6b | ko | mixed | group:128 | mixed:lm=4,head=8 | 32 | 200 | 3.660 | 0.146 | 0.058 | 0.916 | 346.073 | 0.124 | 2.340 | 3534.000 | large-v3 |
| omnivoice_ko_mixed_lm4head8_nfe32 | omnivoice-0.6b | ko | mixed | per_channel | mixed:lm=4,head=8 | 32 | 200 | 3.515 | 0.145 | 0.061 | 0.842 | 430.278 | 3.291 | 2.590 | 6358.500 | large-v3 |
| omnivoice_ko_fp16_all_nfe32 | omnivoice-0.6b | ko | none | per_channel | all | 32 | 200 | 3.799 | 0.133 | 0.048 |  |  | 0.721 | 2.660 | 5921.700 | large-v3 |
| omnivoice_ko_fp16_all_nfe32_cuda | omnivoice-0.6b | ko | none | per_channel | all | 32 | 200 | 3.826 | 0.133 | 0.046 |  |  | 0.104 | 1.770 | 3528.400 | large-v3 |
| omnivoice_ko_int4wo_lm_nfe32_cuda | omnivoice-0.6b | ko | none | per_channel | all | 32 | 200 | 3.691 | 0.147 | 0.059 | 0.925 | 326.729 | 0.132 | 2.080 | 3539.600 | large-v3 |
| omnivoice_ko_int8dyn_lm_nfe32_cuda | omnivoice-0.6b | ko | none | per_channel | all | 32 | 200 | 3.799 | 0.135 | 0.051 | 0.945 | 299.679 | 1.209 | 1.970 | 3538.600 | large-v3 |
| omnivoice_ko_int8wo_lm_nfe32_cuda | omnivoice-0.6b | ko | none | per_channel | all | 32 | 200 | 3.808 | 0.127 | 0.047 | 0.957 | 282.796 | 0.138 | 2.630 | 3541.500 | large-v3 |
| omnivoice_ko_w4_all_nfe32_g128 | omnivoice-0.6b | ko | w4 | group:128 | all | 32 | 200 | 3.133 | 0.146 | 0.056 | 0.877 | 423.195 | 6.092 | 2.510 | 6439.400 | large-v3 |
| omnivoice_ko_w4g128_all_nfe32_cuda | omnivoice-0.6b | ko | w4 | group:128 | all | 32 | 200 | 3.143 | 0.137 | 0.056 | 0.877 | 419.063 | 0.091 | 1.710 | 3530.300 | large-v3 |
| omnivoice_ko_w4g128_lm_nfe32_cuda | omnivoice-0.6b | ko | w4 | group:128 | lm | 32 | 200 | 3.667 | 0.137 | 0.052 | 0.917 | 343.720 | 0.125 | 2.220 | 3528.000 | large-v3 |
| omnivoice_ko_w4_all_nfe32 | omnivoice-0.6b | ko | w4 | per_channel | all | 32 | 200 | 2.207 | 0.149 | 0.054 | 0.801 | 465.457 | 0.692 | 2.790 | 6513.900 | large-v3 |
| omnivoice_ko_w4_codec_nfe32_cuda | omnivoice-0.6b | ko | w4 | per_channel | codec | 32 | 200 | 3.005 | 0.128 | 0.047 | 0.985 | 221.932 | 0.145 | 2.690 | 3531.700 | large-v3 |
| omnivoice_ko_w4_head_nfe32_cuda | omnivoice-0.6b | ko | w4 | per_channel | head | 32 | 200 | 2.711 | 0.144 | 0.052 | 0.877 | 397.909 | 0.144 | 2.290 | 3532.900 | large-v3 |
| omnivoice_ko_w4_lm_nfe32_cuda | omnivoice-0.6b | ko | w4 | per_channel | lm | 32 | 200 | 3.496 | 0.143 | 0.055 | 0.850 | 420.546 | 0.125 | 2.010 | 3533.800 | large-v3 |
| omnivoice_ko_w4_proj_nfe32_cuda | omnivoice-0.6b | ko | w4 | per_channel | proj | 32 | 200 | 3.529 | 0.143 | 0.059 | 0.889 | 376.128 | 0.149 | 2.430 | 3530.900 | large-v3 |
| omnivoice_ko_w6_all_nfe32 | omnivoice-0.6b | ko | w6 | per_channel | all | 32 | 200 | 3.689 | 0.132 | 0.051 | 0.926 | 327.476 | 0.717 | 2.800 | 6464.700 | large-v3 |
| omnivoice_ko_w8_all_nfe32 | omnivoice-0.6b | ko | w8 | per_channel | all | 32 | 200 | 3.818 | 0.133 | 0.052 | 0.956 | 273.508 | 0.719 | 2.600 | 6498.700 | large-v3 |
| omnivoice_ko_fp16c_all_nfe8_cuda | omnivoice-0.6b | ko | none | per_channel | all | 8 | 200 | 3.564 | 0.157 | 0.064 |  |  | 0.071 | 2.010 | 3538.100 | large-v3 |
| omnivoice_ko_int4wo_lm_nfe8_cuda | omnivoice-0.6b | ko | none | per_channel | all | 8 | 200 | 3.389 | 0.159 | 0.061 | 0.946 | 346.024 | 0.093 | 1.920 | 3544.600 | large-v3 |
| orpheus_en_mixed_nocodec4codec8 | orpheus-3b-0.1-ft | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 4.219 | 0.039 | 0.025 | 0.964 | 282.842 | 1.792 | 7.880 | 22963.900 | large-v3 |
| orpheus_en_w4a8sim_pchannel_nocodec4codec8 | orpheus-3b-0.1-ft | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 4.098 | 0.046 | 0.030 | 0.963 | 296.766 | 2.050 | 5.730 | 22963.900 | large-v3 |
| orpheus_en_a8sim_pchannel_all | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.120 | 0.042 | 0.028 | 0.963 | 285.776 | 2.013 | 6.010 | 22970.000 | large-v3 |
| orpheus_en_a8sim_ptensor_all | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.027 | 0.107 | 0.068 | 0.917 | 441.134 | 1.980 | 6.120 | 22970.300 | large-v3 |
| orpheus_en_fp_all | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.253 | 0.037 | 0.025 |  |  | 1.783 | 160.270 | 23122.100 | large-v3 |
| orpheus_en_fp_all_sb881 | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.263 | 0.038 | 0.025 |  |  | 2.096 | 10.930 | 22963.500 | large-v3 |
| orpheus_en_fp_all_sb882 | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.259 | 0.041 | 0.025 |  |  | 1.022 | 6.130 | 22971.900 | large-v3 |
| orpheus_en_int4wo_compiled | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.259 | 0.042 | 0.027 | 0.966 | 271.364 | 0.589 | 5.730 | 22968.200 | large-v3 |
| orpheus_en_int4wo_compiled_sb881 | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.274 | 0.083 | 0.068 | 0.969 | 272.362 | 0.669 | 6.120 | 22969.900 | large-v3 |
| orpheus_en_int4wo_compiled_sb882 | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.281 | 0.036 | 0.024 | 0.967 | 273.521 | 0.664 | 6.050 | 22967.500 | large-v3 |
| orpheus_en_int8wo_compiled | orpheus-3b-0.1-ft | en | none | per_channel | all |  | 200 | 4.262 | 0.041 | 0.029 | 0.970 | 268.732 | 1.381 | 8.460 | 22964.700 | large-v3 |
| orpheus_en_w4_all_g128 | orpheus-3b-0.1-ft | en | w4 | group:128 | all |  | 200 | 4.067 | 0.047 | 0.031 | 0.960 | 291.498 | 1.784 | 8.760 | 22965.600 | large-v3 |
| orpheus_en_w4_all_g128_sb881 | orpheus-3b-0.1-ft | en | w4 | group:128 | all |  | 200 | 4.092 | 0.040 | 0.028 | 0.963 | 293.091 | 1.812 | 11.030 | 22960.400 | large-v3 |
| orpheus_en_w4_codec_g128 | orpheus-3b-0.1-ft | en | w4 | group:128 | codec |  | 200 | 4.141 | 0.039 | 0.025 | 0.987 | 133.885 | 1.633 | 7.790 | 22964.600 | large-v3 |
| orpheus_en_w4_all_g128x2l | orpheus-3b-0.1-ft | en | w4 | group:128:2l | all |  | 200 | 4.106 | 0.042 | 0.029 | 0.957 | 291.192 | 2.092 | 11.270 | 22963.600 | large-v3 |
| orpheus_en_w4_all_g256 | orpheus-3b-0.1-ft | en | w4 | group:256 | all |  | 200 | 4.090 | 0.041 | 0.026 | 0.962 | 298.156 | 1.854 | 9.050 | 22965.300 | large-v3 |
| orpheus_en_w4_all | orpheus-3b-0.1-ft | en | w4 | per_channel | all |  | 200 | 3.940 | 0.042 | 0.026 | 0.956 | 306.393 | 1.783 | 21.060 | 22961.400 | large-v3 |
| orpheus_en_w4_all_sb881 | orpheus-3b-0.1-ft | en | w4 | per_channel | all |  | 200 | 3.987 | 0.041 | 0.027 | 0.957 | 305.265 | 1.951 | 18.420 | 22934.500 | large-v3 |
| orpheus_en_w4_codec | orpheus-3b-0.1-ft | en | w4 | per_channel | codec |  | 200 | 3.994 | 0.035 | 0.023 | 0.985 | 163.325 | 1.824 | 7.670 | 22961.900 | large-v3 |
| orpheus_en_w4_lm | orpheus-3b-0.1-ft | en | w4 | per_channel | lm |  | 200 | 4.257 | 0.043 | 0.029 | 0.966 | 282.472 | 1.769 | 23.780 | 22962.500 | large-v3 |
| orpheus_en_w4_lm_head | orpheus-3b-0.1-ft | en | w4 | per_channel | lm_head |  | 200 | 4.259 | 0.040 | 0.026 | 0.967 | 272.134 | 1.870 | 11.020 | 22960.600 | large-v3 |
| orpheus_en_w4_nocodec | orpheus-3b-0.1-ft | en | w4 | per_channel | nocodec |  | 200 | 4.220 | 0.039 | 0.025 | 0.965 | 282.757 | 1.700 | 10.680 | 22961.500 | large-v3 |
| orpheus_en_w4_all_ptensor | orpheus-3b-0.1-ft | en | w4 | per_tensor | all |  | 200 | 1.385 | 0.995 | 0.920 | 0.451 | 498.296 | 1.800 | 13.490 | 22961.600 | large-v3 |
| orpheus_en_w8_all | orpheus-3b-0.1-ft | en | w8 | per_channel | all |  | 200 | 4.277 | 0.042 | 0.027 | 0.970 | 267.963 | 1.751 | 8.880 | 22964.800 | large-v3 |
| styletts2_en_mixed_nodec4dec8 | styletts2-ljspeech | en | mixed | per_channel | mixed:nodecoder=4,decoder=8 |  | 200 | 4.251 | 0.044 | 0.028 | 0.979 | 311.203 | 0.018 | 4.340 | 3846.700 | large-v3 |
| styletts2_en_w4a8sim_pchannel_nodec4dec8 | styletts2-ljspeech | en | mixed | per_channel | mixed:nodecoder=4,decoder=8 |  | 200 | 4.237 | 0.045 | 0.030 | 0.979 | 312.019 | 0.015 | 2.420 | 3856.800 | large-v3 |
| styletts2_en_a8sim_pchannel_all | styletts2-ljspeech | en | none | per_channel | all |  | 200 | 4.443 | 0.048 | 0.031 | 0.999 | 91.605 | 0.017 | 4.490 | 3844.900 | large-v3 |
| styletts2_en_a8sim_ptensor_all | styletts2-ljspeech | en | none | per_channel | all |  | 200 | 4.163 | 0.045 | 0.028 | 0.980 | 282.222 | 0.016 | 2.410 | 3843.800 | large-v3 |
| styletts2_en_fp_all | styletts2-ljspeech | en | none | per_channel | all |  | 200 | 4.455 | 0.048 | 0.031 |  |  | 0.027 | 4.090 | 3826.600 | large-v3 |
| styletts2_en_w4_all_g128 | styletts2-ljspeech | en | w4 | group:128 | all |  | 200 | 4.396 | 0.050 | 0.032 | 0.986 | 281.694 | 0.012 | 4.560 | 3820.900 | large-v3 |
| styletts2_en_w4_decoder_g128 | styletts2-ljspeech | en | w4 | group:128 | decoder |  | 200 | 4.403 | 0.053 | 0.034 | 0.994 | 152.756 | 0.018 | 3.440 | 3833.100 | large-v3 |
| styletts2_en_w4_all_g128x2l | styletts2-ljspeech | en | w4 | group:128:2l | all |  | 200 | 4.397 | 0.051 | 0.033 | 0.987 | 279.853 | 0.016 | 5.090 | 3836.900 | large-v3 |
| styletts2_en_w4_all | styletts2-ljspeech | en | w4 | per_channel | all |  | 200 | 3.814 | 0.047 | 0.029 | 0.964 | 345.006 | 0.024 | 6.150 | 3854.800 | large-v3 |
| styletts2_en_w4_bert | styletts2-ljspeech | en | w4 | per_channel | bert |  | 200 | 4.425 | 0.050 | 0.032 | 0.989 | 262.479 | 0.016 | 4.710 | 3821.800 | large-v3 |
| styletts2_en_w4_decoder | styletts2-ljspeech | en | w4 | per_channel | decoder |  | 200 | 4.340 | 0.052 | 0.034 | 0.991 | 184.846 | 0.016 | 3.450 | 3828.100 | large-v3 |
| styletts2_en_w4_diffusion | styletts2-ljspeech | en | w4 | per_channel | diffusion |  | 200 | 4.408 | 0.047 | 0.032 | 0.990 | 211.559 | 0.009 | 2.490 | 3844.100 | large-v3 |
| styletts2_en_w4_nodecoder | styletts2-ljspeech | en | w4 | per_channel | nodecoder |  | 200 | 4.254 | 0.045 | 0.029 | 0.980 | 310.081 | 0.025 | 4.910 | 3847.400 | large-v3 |
| styletts2_en_w4_predictor | styletts2-ljspeech | en | w4 | per_channel | predictor |  | 200 | 4.448 | 0.047 | 0.031 | 0.998 | 81.021 | 0.014 | 4.380 | 3824.000 | large-v3 |
| styletts2_en_w4_text_encoder | styletts2-ljspeech | en | w4 | per_channel | text_encoder |  | 200 | 4.455 | 0.048 | 0.030 | 1.000 | 6.335 | 0.026 | 5.020 | 3829.100 | large-v3 |
| styletts2_en_w4_all_ptensor | styletts2-ljspeech | en | w4 | per_tensor | all |  | 200 | 1.346 | 2.053 | 3.367 | 0.642 | 584.828 | 0.012 | 4.460 | 3845.700 | large-v3 |
| styletts2_en_w6_all | styletts2-ljspeech | en | w6 | per_channel | all |  | 200 | 4.435 | 0.042 | 0.029 | 0.995 | 168.280 | 0.016 | 3.170 | 3834.800 | large-v3 |
| styletts2_en_w8_all | styletts2-ljspeech | en | w8 | per_channel | all |  | 200 | 4.450 | 0.039 | 0.028 | 0.998 | 88.459 | 0.018 | 3.520 | 3836.200 | large-v3 |
| supertonic_en_mixed_voc8rest4_nfe12 | supertonic-3 | en | mixed | per_channel | all | 12 | 200 | 4.294 | 0.037 | 0.025 | 0.971 | 236.567 | 0.226 | 0.220 | 641.100 | large-v3 |
| supertonic_en_fp32_all_nfe12 | supertonic-3 | en | none |  | all | 12 | 200 | 4.474 | 0.028 | 0.019 | 0.997 | 75.867 | 0.476 | 0.330 | 637.700 | large-v3 |
| supertonic_en_w4sim_all_nfe12 | supertonic-3 | en | w4sim | per_channel | all | 12 | 200 | 1.627 | 0.058 | 0.036 | 0.854 | 614.750 | 0.386 | 0.320 | 637.700 | large-v3 |
| supertonic_en_w8sim_all_nfe12 | supertonic-3 | en | w8sim | per_channel | all | 12 | 200 | 4.474 | 0.028 | 0.019 | 0.994 | 125.067 | 0.409 | 0.410 | 634.900 | large-v3 |
| supertonic_en_mixed_voc8rest4_nfe4 | supertonic-3 | en | mixed | per_channel | all | 4 | 200 | 3.026 | 0.068 | 0.065 | 0.941 | 392.651 | 0.078 | 0.260 | 630.200 | large-v3 |
| supertonic_en_fp32_all_nfe4 | supertonic-3 | en | none |  | all | 4 | 200 | 3.906 | 0.030 | 0.019 | 0.972 | 278.660 | 0.118 | 0.270 | 639.900 | large-v3 |
| supertonic_en_w4sim_all_nfe4 | supertonic-3 | en | w4sim | per_channel | all | 4 | 200 | 1.362 | 0.103 | 0.064 | 0.859 | 651.463 | 0.139 | 0.350 | 636.300 | large-v3 |
| supertonic_en_w8sim_all_nfe4 | supertonic-3 | en | w8sim | per_channel | all | 4 | 200 | 3.895 | 0.031 | 0.020 | 0.989 | 174.631 | 0.125 | 0.300 | 634.200 | large-v3 |
| supertonic_en_a8sim_pchannel_all_nfe8_r6k | supertonic-3 | en | a8sim | act:per_channel | all | 8 | 200 | 4.243 | 0.027 | 0.019 | 0.987 | 211.146 | 0.580 | 1.270 | 1280.400 | large-v3 |
| supertonic_en_a8sim_pchannel_vocoder_nfe8_r6k | supertonic-3 | en | a8sim | act:per_channel | vocoder | 8 | 200 | 4.273 | 0.028 | 0.019 | 0.988 | 197.757 | 0.534 | 2.240 | 566.400 | large-v3 |
| supertonic_en_w4a8sim_pchannel_all_g128_nfe8_r6k | supertonic-3 | en | a8sim | act:per_channel+w4:group:128 | all | 8 | 200 | 1.729 | 0.040 | 0.025 | 0.919 | 546.207 | 0.798 | 2.360 | 1289.600 | large-v3 |
| supertonic_en_w4a8sim_pchannel_novoc_g128_nfe8_r6k | supertonic-3 | en | a8sim | act:per_channel+w4:group:128 | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.374 | 0.034 | 0.023 | 0.979 | 213.102 | 0.665 | 1.830 | 1289.700 | large-v3 |
| supertonic_en_w8a8sim_pchannel_all_nfe8_r6k | supertonic-3 | en | a8sim | act:per_channel+w8:per_channel | all | 8 | 200 | 4.160 | 0.029 | 0.019 | 0.981 | 257.920 | 0.582 | 1.490 | 1285.300 | large-v3 |
| supertonic_en_w8a8sim_pchannel_novoc_nfe8_r6k | supertonic-3 | en | a8sim | act:per_channel+w8:per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.467 | 0.031 | 0.020 | 0.994 | 107.640 | 0.639 | 2.540 | 1289.500 | large-v3 |
| supertonic_en_a8sim_ptensor_all_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor | all | 8 | 200 | 1.481 | 1.330 | 0.915 | 0.755 | 575.526 | 0.566 | 1.680 | 1286.200 | large-v3 |
| supertonic_en_a8sim_ptensor_allops_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor | all | 8 | 200 | 1.438 | 1.206 | 0.809 | 0.743 | 577.042 | 0.582 | 1.520 | 1285.900 | large-v3 |
| supertonic_en_a8sim_ptensor_novoc_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.398 | 0.031 | 0.021 | 0.986 | 177.244 | 0.523 | 1.670 | 1288.600 | large-v3 |
| supertonic_en_a8sim_ptensor_vocoder_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor | vocoder | 8 | 200 | 1.494 | 1.295 | 0.859 | 0.746 | 577.690 | 0.586 | 1.960 | 570.800 | large-v3 |
| supertonic_en_w4a8sim_ptensor_all_g128_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor+w4:group:128 | all | 8 | 200 | 1.275 | 1.397 | 0.943 | 0.636 | 628.583 | 0.784 | 2.700 | 1288.400 | large-v3 |
| supertonic_en_w4a8sim_ptensor_novoc_g128_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor+w4:group:128 | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.242 | 0.038 | 0.024 | 0.972 | 239.102 | 0.648 | 1.870 | 1288.700 | large-v3 |
| supertonic_en_w8a8sim_ptensor_all_nfe8_r6k | supertonic-3 | en | a8sim | act:per_tensor+w8:per_channel | all | 8 | 200 | 1.465 | 1.208 | 0.815 | 0.748 | 565.505 | 0.574 | 1.360 | 1288.400 | large-v3 |
| supertonic_en_a8sim_ptoken_vocoder_nfe8_r6k | supertonic-3 | en | a8sim | act:per_token | vocoder | 8 | 200 | 4.396 | 0.027 | 0.019 | 0.994 | 124.541 | 0.545 | 1.770 | 575.400 | large-v3 |
| supertonic_en_w4a8sim_ptoken_all_g128_nfe8_r6k | supertonic-3 | en | a8sim | act:per_token+w4:group:128 | all | 8 | 200 | 1.560 | 0.037 | 0.022 | 0.915 | 557.472 | 0.776 | 2.800 | 1288.500 | large-v3 |
| supertonic_en_dyn8_all_nfe8 | supertonic-3 | en | dyn8 |  | all | 8 | 200 | 1.369 | 1.107 | 0.754 | 0.709 | 510.986 | 0.334 | 0.520 | 361.900 | large-v3 |
| supertonic_en_dyn8_all_nfe8_r6k | supertonic-3 | en | dyn8 |  | all | 8 | 200 | 1.342 | 1.068 | 0.730 | 0.709 | 511.591 | 0.407 | 0.840 | 824.000 | large-v3 |
| supertonic_en_dyn8_novoc_nfe8 | supertonic-3 | en | dyn8 |  | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.433 | 0.030 | 0.018 | 0.989 | 156.644 | 0.656 | 0.560 | 1785.400 | large-v3 |
| supertonic_en_dyn8_novoc_nfe8_r6k | supertonic-3 | en | dyn8 |  | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.436 | 0.029 | 0.019 | 0.989 | 158.029 | 0.384 | 1.000 | 823.600 | large-v3 |
| supertonic_en_dyn8_vocoder_nfe8 | supertonic-3 | en | dyn8 |  | vocoder | 8 | 200 | 1.362 | 1.119 | 0.769 | 0.710 | 511.588 | 0.228 | 0.220 | 920.700 | large-v3 |
| supertonic_en_dyn8mm_all_nfe8_r6k | supertonic-3 | en | dyn8mm | per_channel | all | 8 | 200 | 4.467 | 0.029 | 0.019 | 0.995 | 96.300 | 0.166 | 0.790 | 1036.500 | large-v3 |
| supertonic_en_fp32rw_novoc_nfe8_r6k | supertonic-3 | en | fp32rw | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.473 | 0.028 | 0.019 | 1.000 | 0.098 | 0.105 | 1.080 | 827.100 | large-v3 |
| supertonic_en_mixed_voc6rest3_nfe8 | supertonic-3 | en | mixed | per_channel | all | 8 | 200 | 1.234 | 1.972 | 1.204 | 0.654 | 633.503 | 2.249 | 0.230 | 1685.200 | large-v3 |
| supertonic_en_mixed_voc6rest4_nfe8 | supertonic-3 | en | mixed | per_channel | all | 8 | 200 | 3.567 | 0.040 | 0.025 | 0.959 | 388.682 | 2.627 | 0.210 | 1685.100 | large-v3 |
| supertonic_en_mixed_voc8rest3_nfe8 | supertonic-3 | en | mixed | per_channel | all | 8 | 200 | 1.232 | 2.012 | 1.301 | 0.693 | 623.841 | 0.215 | 0.240 | 1685.000 | large-v3 |
| supertonic_en_mixed_voc8rest4_nfe8 | supertonic-3 | en | mixed | per_channel | all | 8 | 200 | 4.252 | 0.039 | 0.025 | 0.969 | 238.664 | 0.227 | 0.260 | 634.000 | large-v3 |
| supertonic_en_fp32_all_nfe8 | supertonic-3 | en | none |  | all | 8 | 200 | 4.473 | 0.028 | 0.019 |  |  | 1.082 | 0.440 | 626.500 | large-v3 |
| supertonic_en_fp32_all_nfe8_r6k | supertonic-3 | en | none |  | all | 8 | 200 | 4.473 | 0.028 | 0.019 |  |  | 0.146 | 0.860 | 561.800 | large-v3 |
| supertonic_en_fp32_all_nfe8_r6k_sb771 | supertonic-3 | en | none |  | all | 8 | 200 | 4.470 | 0.032 | 0.020 |  |  | 0.167 | 0.870 | 561.100 | large-v3 |
| supertonic_en_fp32_all_nfe8_r6k_sb772 | supertonic-3 | en | none |  | all | 8 | 200 | 4.471 | 0.031 | 0.020 |  |  | 0.166 | 0.880 | 563.100 | large-v3 |
| supertonic_en_stat8_all_nfe8 | supertonic-3 | en | stat8 | per_channel | all | 8 | 200 | 1.430 | 1.080 | 0.883 | 0.626 | 734.505 | 0.076 | 0.990 | 2757.200 | large-v3 |
| supertonic_en_stat8_all_nfe8_r6k | supertonic-3 | en | stat8 | per_channel | all | 8 | 200 | 1.310 | 1.048 | 0.884 | 0.564 | 739.600 | 0.173 | 2.000 | 1827.700 | large-v3 |
| supertonic_en_stat8p_all_nfe8_r6k | supertonic-3 | en | stat8 | per_channel | all | 8 | 200 | 1.530 | 1.348 | 0.924 | 0.677 | 687.305 | 0.339 | 2.820 | 12943.900 | large-v3 |
| supertonic_en_stat8_novoc_nfe8 | supertonic-3 | en | stat8 | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 1.498 | 0.056 | 0.035 | 0.922 | 334.323 | 0.045 | 0.510 | 2753.000 | large-v3 |
| supertonic_en_w4nbits_all_nfe8_r6k | supertonic-3 | en | w4nbits | per_channel | all | 8 | 200 | 2.092 | 0.038 | 0.046 | 0.947 | 441.075 | 0.218 | 1.090 | 848.400 | large-v3 |
| supertonic_en_w4nbits_novoc_nfe8_r6k | supertonic-3 | en | w4nbits | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.406 | 0.033 | 0.020 | 0.983 | 202.750 | 0.135 | 1.100 | 849.500 | large-v3 |
| supertonic_en_w4nbitsraw_novoc_nfe8_r6k | supertonic-3 | en | w4nbitsraw | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.450 | 0.027 | 0.018 | 0.994 | 110.962 | 0.203 | 0.820 | 626.700 | large-v3 |
| supertonic_en_w4sim_all_nfe8_g128 | supertonic-3 | en | w4sim | group:128 | all | 8 | 200 | 1.672 | 0.038 | 0.023 | 0.916 | 555.121 | 0.162 | 0.220 | 633.900 | large-v3 |
| supertonic_en_w4sim_all_nfe8_g128_r6k | supertonic-3 | en | w4sim | group:128 | all | 8 | 200 | 1.672 | 0.038 | 0.023 | 0.916 | 555.121 | 0.265 | 1.160 | 1051.600 | large-v3 |
| supertonic_en_w4sim_novoc_g128_nfe8_r6k | supertonic-3 | en | w4sim | group:128 | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.371 | 0.033 | 0.021 | 0.979 | 213.119 | 0.706 | 1.900 | 1053.900 | large-v3 |
| supertonic_en_w4sim_vocoder_nfe8_g128 | supertonic-3 | en | w4sim | group:128 | vocoder | 8 | 200 | 1.747 | 0.030 | 0.018 | 0.909 | 552.365 | 2.477 | 0.250 | 1105.400 | large-v3 |
| supertonic_en_w4sim_all_nfe8_g128x2l_r6k | supertonic-3 | en | w4sim | group:128:2l | all | 8 | 200 | 1.636 | 0.037 | 0.022 | 0.915 | 560.008 | 0.311 | 1.130 | 1052.300 | large-v3 |
| supertonic_en_w4sim_all_nfe8 | supertonic-3 | en | w4sim | per_channel | all | 8 | 200 | 1.677 | 0.060 | 0.038 | 0.850 | 614.012 | 0.159 | 0.210 | 631.500 | large-v3 |
| supertonic_en_w4sim_all_nfe8_r6k | supertonic-3 | en | w4sim | per_channel | all | 8 | 200 | 1.677 | 0.060 | 0.037 | 0.850 | 614.018 | 0.174 | 0.720 | 1054.000 | large-v3 |
| supertonic_en_w4sim_all_nfe8_r6k_sb771 | supertonic-3 | en | w4sim | per_channel | all | 8 | 200 | 1.677 | 0.057 | 0.033 | 0.847 | 613.131 | 0.166 | 1.340 | 555.400 | large-v3 |
| supertonic_en_w4sim_all_nfe8_r6k_sb772 | supertonic-3 | en | w4sim | per_channel | all | 8 | 200 | 1.684 | 0.053 | 0.031 | 0.847 | 612.911 | 0.168 | 0.760 | 555.000 | large-v3 |
| supertonic_en_w4sim_duration_predictor_nfe8 | supertonic-3 | en | w4sim | per_channel | duration_predictor | 8 | 200 | 4.451 | 0.030 | 0.018 | 0.989 | 170.350 | 0.241 | 0.290 | 640.100 | large-v3 |
| supertonic_en_w4sim_text_encoder_nfe8 | supertonic-3 | en | w4sim | per_channel | text_encoder | 8 | 200 | 4.475 | 0.033 | 0.022 | 0.989 | 146.997 | 0.238 | 0.320 | 759.000 | large-v3 |
| supertonic_en_w4sim_novoc_nfe8_r6k | supertonic-3 | en | w4sim | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 4.290 | 0.040 | 0.026 | 0.969 | 233.206 | 0.300 | 1.090 | 1053.200 | large-v3 |
| supertonic_en_w4sim_vector_estimator_nfe8 | supertonic-3 | en | w4sim | per_channel | vector_estimator | 8 | 200 | 4.307 | 0.035 | 0.022 | 0.974 | 202.807 | 0.236 | 0.250 | 1685.000 | large-v3 |
| supertonic_en_w4sim_vocoder_nfe8 | supertonic-3 | en | w4sim | per_channel | vocoder | 8 | 200 | 1.607 | 0.039 | 0.023 | 0.877 | 606.476 | 0.249 | 0.280 | 1105.700 | large-v3 |
| supertonic_en_w4sim_all_nfe8_ptensor | supertonic-3 | en | w4sim | per_tensor | all | 8 | 200 | 1.397 | 0.993 | 0.903 | 0.575 | 1085.679 | 0.155 | 0.200 | 639.500 | large-v3 |
| supertonic_en_w4smooth025_vocoder_nfe8_r6k | supertonic-3 | en | w4smooth | per_channel | vocoder | 8 | 200 | 1.404 | 0.030 | 0.019 | 0.933 | 498.188 | 0.240 | 0.850 | 557.500 | large-v3 |
| supertonic_en_w4smooth05_vocoder_nfe8_r6k | supertonic-3 | en | w4smooth | per_channel | vocoder | 8 | 200 | 1.404 | 0.032 | 0.019 | 0.915 | 442.232 | 0.270 | 0.590 | 892.500 | large-v3 |
| supertonic_en_w4smooth075_vocoder_nfe8_r6k | supertonic-3 | en | w4smooth | per_channel | vocoder | 8 | 200 | 1.228 | 0.032 | 0.021 | 0.857 | 500.369 | 0.171 | 0.830 | 560.600 | large-v3 |
| supertonic_en_w6sim_all_nfe8 | supertonic-3 | en | w6sim | per_channel | all | 8 | 200 | 3.910 | 0.031 | 0.020 | 0.978 | 352.680 | 1.086 | 0.730 | 1552.400 | large-v3 |
| supertonic_en_w8sim_all_nfe8 | supertonic-3 | en | w8sim | per_channel | all | 8 | 200 | 4.470 | 0.029 | 0.019 | 0.993 | 125.136 | 0.958 | 0.890 | 1689.400 | large-v3 |
| supertonic_en_w8sim_all_nfe8_r6k | supertonic-3 | en | w8sim | per_channel | all | 8 | 200 | 4.470 | 0.029 | 0.019 | 0.993 | 125.136 | 0.255 | 1.260 | 1052.900 | large-v3 |
| supertonic_en_w8sim_all_nfe8_ptensor | supertonic-3 | en | w8sim | per_tensor | all | 8 | 200 | 2.832 | 0.029 | 0.019 | 0.924 | 358.199 | 0.174 | 0.210 | 1684.000 | large-v3 |
| supertonic_ko_a8sim_pchannel_vocoder_nfe8_r6k | supertonic-3 | ko | a8sim | act:per_channel | vocoder | 8 | 200 | 3.423 | 0.135 | 0.051 | 0.983 | 220.430 | 0.468 | 1.870 | 573.900 | large-v3 |
| supertonic_ko_w4a8sim_pchannel_all_g128_nfe8_r6k | supertonic-3 | ko | a8sim | act:per_channel+w4:group:128 | all | 8 | 200 | 1.430 | 0.168 | 0.064 | 0.885 | 559.015 | 0.749 | 2.880 | 582.300 | large-v3 |
| supertonic_ko_a8sim_ptensor_vocoder_nfe8_r6k | supertonic-3 | ko | a8sim | act:per_tensor | vocoder | 8 | 200 | 1.280 | 1.012 | 0.994 | 0.581 | 600.357 | 0.498 | 1.830 | 572.800 | large-v3 |
| supertonic_ko_w4a8sim_ptensor_novoc_g128_nfe8_r6k | supertonic-3 | ko | a8sim | act:per_tensor+w4:group:128 | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 3.553 | 0.148 | 0.059 | 0.983 | 255.708 | 0.729 | 2.420 | 580.200 | large-v3 |
| supertonic_ko_dyn8_all_nfe8 | supertonic-3 | ko | dyn8 |  | all | 8 | 200 | 1.246 | 1.192 | 1.265 | 0.451 | 576.754 | 0.332 | 0.480 | 379.500 | large-v3 |
| supertonic_ko_dyn8_novoc_nfe8 | supertonic-3 | ko | dyn8 |  | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 3.916 | 0.130 | 0.052 | 0.993 | 164.023 | 0.343 | 0.670 | 504.800 | large-v3 |
| supertonic_ko_dyn8mm_all_nfe8_r6k | supertonic-3 | ko | dyn8mm | per_channel | all | 8 | 200 | 4.080 | 0.132 | 0.053 | 0.997 | 104.411 | 0.159 | 0.810 | 549.600 | large-v3 |
| supertonic_ko_mixed_voc8rest4_nfe8 | supertonic-3 | ko | mixed | per_channel | all | 8 | 200 | 3.507 | 0.168 | 0.068 | 0.981 | 261.531 | 0.235 | 0.280 | 656.900 | large-v3 |
| supertonic_ko_fp32_all_nfe8 | supertonic-3 | ko | none |  | all | 8 | 200 | 4.103 | 0.132 | 0.052 |  |  | 1.101 | 1.110 | 590.800 | large-v3 |
| supertonic_ko_fp32_all_nfe8_r6k | supertonic-3 | ko | none |  | all | 8 | 200 | 4.103 | 0.132 | 0.052 |  |  | 0.138 | 0.640 | 569.200 | large-v3 |
| supertonic_ko_stat8_all_nfe8 | supertonic-3 | ko | stat8 | per_channel | all | 8 | 200 | 1.430 | 1.000 | 0.933 | 0.523 | 745.794 | 0.067 | 0.790 | 425.700 | large-v3 |
| supertonic_ko_stat8_novoc_nfe8 | supertonic-3 | ko | stat8 | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 1.395 | 0.227 | 0.101 | 0.927 | 331.508 | 0.045 | 0.520 | 553.300 | large-v3 |
| supertonic_ko_w4nbits_novoc_nfe8_r6k | supertonic-3 | ko | w4nbits | per_channel | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 3.973 | 0.139 | 0.052 | 0.987 | 216.780 | 0.080 | 0.950 | 325.500 | large-v3 |
| supertonic_ko_w4sim_all_nfe8_g128_r6k | supertonic-3 | ko | w4sim | group:128 | all | 8 | 200 | 1.399 | 0.161 | 0.058 | 0.892 | 572.460 | 0.674 | 2.860 | 574.000 | large-v3 |
| supertonic_ko_w4sim_novoc_g128_nfe8_r6k | supertonic-3 | ko | w4sim | group:128 | text_encoder,duration_predictor,vector_estimator | 8 | 200 | 3.872 | 0.145 | 0.055 | 0.987 | 229.367 | 0.410 | 1.750 | 571.200 | large-v3 |
| supertonic_ko_w4sim_all_nfe8 | supertonic-3 | ko | w4sim | per_channel | all | 8 | 200 | 1.527 | 0.287 | 0.130 | 0.798 | 630.526 | 0.160 | 0.220 | 659.000 | large-v3 |
| supertonic_ko_w6sim_all_nfe8 | supertonic-3 | ko | w6sim | per_channel | all | 8 | 200 | 3.025 | 0.140 | 0.051 | 0.975 | 367.419 | 1.039 | 1.270 | 674.100 | large-v3 |
| supertonic_ko_w8sim_all_nfe8 | supertonic-3 | ko | w8sim | per_channel | all | 8 | 200 | 4.056 | 0.133 | 0.051 | 0.995 | 144.663 | 1.030 | 1.060 | 637.200 | large-v3 |
| voxcpm_en_w4_all_g128_gptqdit_smoothvae | voxcpm-0.5b | en | mixed | group:128 | mixed:lm=4,reslm=4,encoder=4,proj=4,dit=4,vae=4 | 10 | 200 | 3.141 | 0.034 | 0.027 | 0.860 | 503.994 | 0.402 | 4.490 | 4488.200 | large-v3 |
| voxcpm_en_mixed_lm4g128_dit8_vae8 | voxcpm-0.5b | en | mixed | group:128 | mixed:lm=4,reslm=4,encoder=4,proj=4,dit=8,vae=8 | 10 | 200 | 3.946 | 0.035 | 0.022 | 0.877 | 468.642 | 0.400 | 5.030 | 4485.000 | large-v3 |
| voxcpm_en_mixed_lm4_dit8_vae8 | voxcpm-0.5b | en | mixed | per_channel | mixed:lm=4,reslm=4,encoder=4,proj=4,dit=8,vae=8 | 10 | 200 | 3.798 | 0.035 | 0.025 | 0.837 | 526.395 | 0.411 | 4.440 | 4484.700 | large-v3 |
| voxcpm_en_w4_nodit | voxcpm-0.5b | en | mixed | per_channel | mixed:lm=4,reslm=4,encoder=4,proj=4,vae=4 | 10 | 200 | 2.403 | 0.034 | 0.021 | 0.844 | 523.906 | 0.399 | 4.550 | 4484.700 | large-v3 |
| voxcpm_en_fp_all | voxcpm-0.5b | en | none | per_channel | all | 10 | 200 | 4.151 | 0.043 | 0.032 |  |  | 0.496 | 5.350 | 4485.100 | large-v3 |
| voxcpm_en_fp_all_sb771 | voxcpm-0.5b | en | none | per_channel | all | 10 | 200 | 4.211 | 0.030 | 0.019 | 0.767 | 579.519 | 0.391 | 4.470 | 4486.900 | large-v3 |
| voxcpm_en_int4wo_lm | voxcpm-0.5b | en | none | per_channel | all | 10 | 200 | 4.182 | 0.029 | 0.019 | 0.903 | 385.328 | 0.452 | 4.480 | 4484.800 | large-v3 |
| voxcpm_en_int8wo_lm | voxcpm-0.5b | en | none | per_channel | all | 10 | 200 | 4.128 | 0.045 | 0.034 | 0.961 | 278.279 | 0.455 | 4.510 | 4486.000 | large-v3 |
| voxcpm_en_w4_all_g128 | voxcpm-0.5b | en | w4 | group:128 | all | 10 | 200 | 1.995 | 0.043 | 0.029 | 0.821 | 572.345 | 0.460 | 5.420 | 4487.700 | large-v3 |
| voxcpm_en_w4_dit_g128 | voxcpm-0.5b | en | w4 | group:128 | dit | 10 | 200 | 2.894 | 0.032 | 0.021 | 0.825 | 543.642 | 0.403 | 4.470 | 4487.000 | large-v3 |
| voxcpm_en_w4_dit_gptq_g128 | voxcpm-0.5b | en | w4 | group:128 | dit | 10 | 200 | 3.736 | 0.034 | 0.021 | 0.881 | 459.421 | 0.412 | 6.000 | 4486.000 | large-v3 |
| voxcpm_en_w4_lm_g128 | voxcpm-0.5b | en | w4 | group:128 | lm | 10 | 200 | 4.179 | 0.034 | 0.025 | 0.891 | 416.470 | 0.431 | 4.990 | 4484.700 | large-v3 |
| voxcpm_en_w4_vae_g128 | voxcpm-0.5b | en | w4 | group:128 | vae | 10 | 200 | 3.898 | 0.045 | 0.035 | 0.991 | 206.333 | 0.403 | 4.500 | 4485.500 | large-v3 |
| voxcpm_en_w4_vae_smooth_g128 | voxcpm-0.5b | en | w4 | group:128 | vae | 10 | 200 | 3.865 | 0.047 | 0.036 | 0.989 | 219.125 | 0.400 | 4.570 | 4490.400 | large-v3 |
| voxcpm_en_w4_all | voxcpm-0.5b | en | w4 | per_channel | all | 10 | 200 | 1.271 | 0.150 | 0.111 | 0.723 | 626.089 | 0.466 | 4.890 | 4484.200 | large-v3 |
| voxcpm_en_w4_all_sb771 | voxcpm-0.5b | en | w4 | per_channel | all | 10 | 200 | 1.262 | 0.147 | 0.104 | 0.729 | 627.063 | 0.401 | 4.540 | 4483.800 | large-v3 |
| voxcpm_en_w4_dit | voxcpm-0.5b | en | w4 | per_channel | dit | 10 | 200 | 1.418 | 0.143 | 0.119 | 0.747 | 630.808 | 0.442 | 4.980 | 4486.900 | large-v3 |
| voxcpm_en_w4_dit_gptq | voxcpm-0.5b | en | w4 | per_channel | dit | 10 | 200 | 3.439 | 0.041 | 0.048 | 0.887 | 475.965 | 0.412 | 4.530 | 4488.700 | large-v3 |
| voxcpm_en_w4_encoder | voxcpm-0.5b | en | w4 | per_channel | encoder | 10 | 200 | 4.048 | 0.028 | 0.018 | 0.950 | 362.405 | 0.469 | 4.550 | 4487.800 | large-v3 |
| voxcpm_en_w4_lm | voxcpm-0.5b | en | w4 | per_channel | lm | 10 | 200 | 4.229 | 0.035 | 0.023 | 0.856 | 441.132 | 0.446 | 5.280 | 4485.400 | large-v3 |
| voxcpm_en_w4_proj | voxcpm-0.5b | en | w4 | per_channel | proj | 10 | 200 | 4.139 | 0.052 | 0.038 | 0.964 | 286.994 | 0.424 | 4.460 | 4484.800 | large-v3 |
| voxcpm_en_w4_reslm | voxcpm-0.5b | en | w4 | per_channel | reslm | 10 | 200 | 4.053 | 0.036 | 0.027 | 0.892 | 420.201 | 0.418 | 4.750 | 4484.700 | large-v3 |
| voxcpm_en_w4_vae | voxcpm-0.5b | en | w4 | per_channel | vae | 10 | 200 | 2.897 | 0.050 | 0.038 | 0.973 | 296.350 | 0.437 | 4.520 | 4491.200 | large-v3 |
| voxcpm_en_w4_all_ptensor | voxcpm-0.5b | en | w4 | per_tensor | all | 10 | 200 | 1.346 | 0.993 | 0.890 | 0.475 | 593.348 | 0.469 | 5.200 | 4483.400 | large-v3 |
| voxcpm_en_w6_all | voxcpm-0.5b | en | w6 | per_channel | all | 10 | 200 | 4.011 | 0.042 | 0.029 | 0.916 | 388.669 | 0.571 | 6.600 | 4483.700 | large-v3 |
| voxcpm_en_w8_all | voxcpm-0.5b | en | w8 | per_channel | all | 10 | 200 | 4.158 | 0.036 | 0.026 | 0.957 | 286.564 | 0.543 | 6.150 | 4482.600 | large-v3 |
| zonos_en_mixed_nocodec4codec8 | zonos-v0.1-transformer | en | mixed | per_channel | mixed:nocodec=4,codec=8 |  | 200 | 3.180 | 0.124 | 0.081 | 0.972 | 440.481 | 0.734 | 17.280 | 7539.900 | large-v3 |
| zonos_en_a8sim_pchannel_all | zonos-v0.1-transformer | en | none | per_channel | all |  | 200 | 4.260 | 0.042 | 0.026 | 0.984 | 334.217 | 2.533 | 21.360 | 7545.500 | large-v3 |
| zonos_en_a8sim_ptensor_all | zonos-v0.1-transformer | en | none | per_channel | all |  | 200 | 2.937 | 0.127 | 0.084 | 0.963 | 440.238 | 1.704 | 10.700 | 7546.000 | large-v3 |
| zonos_en_fp_all | zonos-v0.1-transformer | en | none | per_channel | all |  | 200 | 4.296 | 0.043 | 0.026 |  |  | 0.711 | 57.900 | 7542.200 | large-v3 |
| zonos_en_fp_all_sb881 | zonos-v0.1-transformer | en | none | per_channel | all |  | 200 | 4.293 | 0.041 | 0.026 |  |  | 0.895 | 15.700 | 7539.500 | large-v3 |
| zonos_en_fp_all_sb882 | zonos-v0.1-transformer | en | none | per_channel | all |  | 200 | 4.312 | 0.038 | 0.026 |  |  | 0.823 | 15.460 | 7541.700 | large-v3 |
| zonos_en_int8wo | zonos-v0.1-transformer | en | none | per_channel | all |  | 200 | 4.305 | 0.038 | 0.024 | 0.985 | 332.673 | 2.064 | 16.370 | 7539.800 | large-v3 |
| zonos_en_w4_all_g128 | zonos-v0.1-transformer | en | w4 | group:128 | all |  | 200 | 4.179 | 0.045 | 0.028 | 0.983 | 366.461 | 0.676 | 53.260 | 7545.600 | large-v3 |
| zonos_en_w4a8sim_pchannel_all_g128 | zonos-v0.1-transformer | en | w4 | group:128 | all |  | 200 | 4.153 | 0.044 | 0.025 | 0.983 | 363.456 | 2.716 | 40.170 | 7546.300 | large-v3 |
| zonos_en_w4_codec_g128 | zonos-v0.1-transformer | en | w4 | group:128 | codec |  | 200 | 4.281 | 0.043 | 0.025 | 0.999 | 54.016 | 0.676 | 15.520 | 7542.100 | large-v3 |
| zonos_en_w4_all_g128x2l | zonos-v0.1-transformer | en | w4 | group:128:2l | all |  | 200 | 4.189 | 0.044 | 0.029 | 0.982 | 366.637 | 1.470 | 14.450 | 7539.000 | large-v3 |
| zonos_en_w4_all_g256 | zonos-v0.1-transformer | en | w4 | group:256 | all |  | 200 | 3.942 | 0.048 | 0.030 | 0.981 | 381.050 | 2.073 | 21.500 | 7538.600 | large-v3 |
| zonos_en_w4_all | zonos-v0.1-transformer | en | w4 | per_channel | all |  | 200 | 3.122 | 0.107 | 0.076 | 0.971 | 444.408 | 0.614 | 53.120 | 7542.600 | large-v3 |
| zonos_en_w4_all_sb881 | zonos-v0.1-transformer | en | w4 | per_channel | all |  | 200 | 3.120 | 0.093 | 0.106 | 0.972 | 442.501 | 0.937 | 14.430 | 7539.900 | large-v3 |
| zonos_en_w4_all_sb882 | zonos-v0.1-transformer | en | w4 | per_channel | all |  | 200 | 3.103 | 0.098 | 0.106 | 0.970 | 446.273 | 0.679 | 16.980 | 7539.900 | large-v3 |
| zonos_en_w4_codec | zonos-v0.1-transformer | en | w4 | per_channel | codec |  | 200 | 4.253 | 0.043 | 0.026 | 0.997 | 102.059 | 0.639 | 33.020 | 7544.400 | large-v3 |
| zonos_en_w4_cond | zonos-v0.1-transformer | en | w4 | per_channel | cond |  | 200 | 4.305 | 0.040 | 0.026 | 0.985 | 335.456 | 0.661 | 30.680 | 7546.100 | large-v3 |
| zonos_en_w4_heads | zonos-v0.1-transformer | en | w4 | per_channel | heads |  | 200 | 4.279 | 0.039 | 0.026 | 0.984 | 339.343 | 0.642 | 55.060 | 7543.300 | large-v3 |
| zonos_en_w4_lm | zonos-v0.1-transformer | en | w4 | per_channel | lm |  | 200 | 3.228 | 0.082 | 0.062 | 0.973 | 432.753 | 0.647 | 50.170 | 7544.500 | large-v3 |
| zonos_en_w4_lm_sb881 | zonos-v0.1-transformer | en | w4 | per_channel | lm |  | 200 | 3.270 | 0.073 | 0.051 | 0.975 | 431.277 | 0.695 | 15.960 | 7541.000 | large-v3 |
| zonos_en_w4_lm_sb882 | zonos-v0.1-transformer | en | w4 | per_channel | lm |  | 200 | 3.221 | 0.078 | 0.072 | 0.974 | 432.917 | 0.886 | 15.230 | 7541.400 | large-v3 |
| zonos_en_w4_nocodec | zonos-v0.1-transformer | en | w4 | per_channel | nocodec |  | 200 | 3.180 | 0.124 | 0.081 | 0.972 | 440.610 | 0.633 | 37.530 | 7539.500 | large-v3 |
| zonos_en_w4_nolm | zonos-v0.1-transformer | en | w4 | per_channel | nolm |  | 200 | 4.249 | 0.041 | 0.026 | 0.983 | 345.684 | 0.595 | 12.710 | 7547.500 | large-v3 |
| zonos_en_w4_all_ptensor | zonos-v0.1-transformer | en | w4 | per_tensor | all |  | 200 | 1.351 | 0.994 | 0.900 | 0.655 | 547.651 | 0.617 | 47.840 | 7547.300 | large-v3 |
| zonos_en_w6_all | zonos-v0.1-transformer | en | w6 | per_channel | all |  | 200 | 4.281 | 0.039 | 0.024 | 0.984 | 338.761 | 0.610 | 51.790 | 7544.600 | large-v3 |
| zonos_en_w8_all | zonos-v0.1-transformer | en | w8 | per_channel | all |  | 200 | 4.296 | 0.039 | 0.025 | 0.985 | 334.315 | 0.607 | 47.780 | 7544.600 | large-v3 |
