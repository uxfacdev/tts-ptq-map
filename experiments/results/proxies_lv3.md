# Second naturalness proxies (lane 4)

NISQA-TTS and DNSMOS P.835 next to UTMOS, per run (results/proxies_lv3.csv). Per reference (one model, platform and language), the Spearman rank correlation between the paired UTMOS deltas and each proxy's paired deltas over that reference's conditions:

| reference (model) | conditions | rho(dUTMOS, dNISQA-TTS) | rho(dUTMOS, dDNSMOS ovrl) | rho(dUTMOS, dDNSMOS sig) |
|---|---|---|---|---|
| csm_en_fp_all | 14 | 0.81 | 0.95 | 0.96 |
| dia_en_fp_all | 12 | 0.91 | 0.99 | 0.96 |
| f5_en_fp32_all_nfe32 | 17 | 0.97 | 0.99 | 0.99 |
| kokoro_en_fp32_all_r6k | 24 | 0.91 | 0.72 | 0.60 |
| kyutai_en_fp_all | 22 | 0.79 | 0.91 | 0.91 |
| mms_en_fp32_all | 13 | 0.85 | 0.88 | 0.85 |
| mms_ko_fp32_all | 12 | 1.00 | 0.47 | 0.01 |
| omnivoice_en_fp16_all_nfe32_cuda | 30 | 0.91 | 0.96 | 0.95 |
| omnivoice_ko_fp16_all_nfe32_cuda | 8 | 0.38 | 0.55 | 0.55 |
| orpheus_en_fp_all | 13 | 0.97 | 0.97 | 0.96 |
| styletts2_en_fp_all | 14 | 0.46 | 0.81 | 0.77 |
| supertonic_en_fp32_all_nfe8_r6k | 21 | 0.89 | 0.74 | 0.75 |
| supertonic_ko_fp32_all_nfe8_r6k | 6 | 0.89 | 0.77 | 0.77 |
| zonos_en_fp_all | 15 | 0.92 | 0.97 | 0.96 |
