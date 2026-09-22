# Across-seed variance of paired deltas (3 seed bases per cell)

Each seed's delta is paired against its SAME-SEED fp baseline on the
same platform. sd/range are across seed bases. Compare the sd to the
effect size and to the sentence-sampling CI half-width in ci.csv.

| condition | seeds | d UTMOS mean | across-seed sd | range | d WER mean | sd |
| --- | --- | --- | --- | --- | --- | --- |
| omnivoice_en_w4_pc_cuda | 3 | -1.8464 | 0.0495 | 0.0914 | +0.0043 | 0.0036 |
| omnivoice_en_w4_g128_cuda | 3 | -0.7474 | 0.0109 | 0.0196 | +0.0037 | 0.0005 |
| omnivoice_en_w4_codec_cuda | 3 | -0.6921 | 0.0158 | 0.0315 | -0.0000 | 0.0013 |
| omnivoice_en_w4_proj_cuda | 3 | -0.1893 | 0.0355 | 0.0652 | -0.0017 | 0.0046 |
| f5_en_w4_pc_cuda | 3 | -1.4903 | 0.0024 | 0.0047 | +0.0021 | 0.0013 |
| f5_en_w4_vocoder_cuda | 3 | -0.9516 | 0.0154 | 0.0272 | +0.0003 | 0.0006 |
| mms_en_w4_pc_cuda | 3 | -0.3506 | 0.0080 | 0.0157 | +0.0130 | 0.0138 |
| mms_en_w4_decoder_cuda | 3 | -0.1994 | 0.0035 | 0.0069 | -0.0038 | 0.0034 |
| zonos_en_w4_pc_cuda | 3 | -1.1852 | 0.0201 | 0.0357 | +0.0585 | 0.0061 |
| zonos_en_w4_lm_cuda | 3 | -1.0605 | 0.0345 | 0.0678 | +0.0368 | 0.0043 |
| orpheus_en_w4_pc_cuda | 2 | -0.2950 | 0.0262 | 0.0370 | +0.0041 | 0.0009 |
| orpheus_en_w4_g128_cuda | 2 | -0.1784 | 0.0105 | 0.0149 | +0.0061 | 0.0061 |
| kyutai_en_w4_lm_cuda | 2 | -0.4708 | 0.0118 | 0.0167 | +0.0029 | 0.0017 |
| kyutai_en_w4_lm_g128_cuda | 2 | -0.0368 | 0.0095 | 0.0134 | +0.0012 | 0.0013 |
| dia_en_w4_pc_cuda | 2 | -1.1700 | 0.0560 | 0.0793 | +0.1778 | 0.0319 |
| supertonic_en_w4sim_pc_r6k | 3 | -2.7923 | 0.0050 | 0.0100 | +0.0266 | 0.0051 |
| chatterbox_en_w4_pc_cuda | 3 | -3.0087 | 0.0154 | 0.0294 | +0.0029 | 0.0017 |
| chatterbox_en_recipe_cuda | 3 | -0.0119 | 0.0044 | 0.0086 | +0.0008 | 0.0015 |
| voxcpm_en_w4_pc_cuda | 2 | -2.9141 | 0.0487 | 0.0689 | +0.1123 | 0.0067 |
| omnivoice_en_int4wo_lm_cuda | 3 | -0.1261 | 0.0149 | 0.0284 | -0.0022 | 0.0045 |
| omnivoice_en_w4a8_recipe_cuda | 3 | -0.1564 | 0.0195 | 0.0369 | -0.0016 | 0.0064 |
| orpheus_en_int4wo_cuda | 3 | +0.0125 | 0.0082 | 0.0161 | +0.0154 | 0.0265 |
