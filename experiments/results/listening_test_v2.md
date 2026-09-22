# Listening test v2 (12 listeners, 1176 MOS ratings, 240 pair judgments)

Listeners: 12 (L1 - L12; names stay in the response files, not in this report). Headphones: 11 of 12. First language: {'Korean': 12}.
Repeated-clip consistency: mean absolute difference 0.38 over 24 repeats.
Leave-one-out listener agreement on clip means: Spearman median 0.79 (min 0.68).
Clip-level MOS vs UTMOS: Spearman 0.91 over 96 clips.

## Part A: MOS per condition (1 - 5), delta vs the model's fp clips, condition UTMOS

| model | condition | n | MOS [95%] | d vs fp | UTMOS |
|---|---|---|---|---|---|
| Supertonic | fp32 | 36 | 4.58 [4.39, 4.78] | +0.00 | 4.49 |
| Supertonic | recipe W4 g128, vocoder fp | 36 | 4.44 [4.17, 4.67] | -0.14 | 4.30 |
| Supertonic | real int4 MatMulNBits, vocoder fp | 36 | 4.53 [4.28, 4.75] | -0.06 | 4.36 |
| Supertonic | real int8, vocoder fp | 36 | 4.67 [4.50, 4.83] | +0.08 | 4.45 |
| Supertonic | W4 all (collapse) | 36 | 1.31 [1.17, 1.47] | -3.28 | 1.65 |
| OmniVoice | fp16 | 36 | 4.75 [4.58, 4.89] | +0.00 | 4.40 |
| OmniVoice | recipe LM W4 g128, head W8 | 48 | 4.46 [4.23, 4.67] | -0.29 | 4.17 |
| OmniVoice | real int4 LM | 36 | 3.97 [3.64, 4.28] | -0.78 | 4.13 |
| OmniVoice | W4 g128 all | 36 | 3.69 [3.33, 4.03] | -1.06 | 3.71 |
| OmniVoice | W4 per-channel all | 36 | 2.25 [1.94, 2.58] | -2.50 | 2.28 |
| Kokoro | fp32 | 36 | 4.75 [4.58, 4.89] | +0.00 | 4.50 |
| Kokoro | real int8 all | 36 | 4.69 [4.44, 4.89] | -0.06 | 4.51 |
| Kokoro | W4 g128 all | 36 | 4.61 [4.36, 4.81] | -0.14 | 4.50 |
| F5-TTS | fp32 | 48 | 4.56 [4.38, 4.75] | +0.00 | 4.46 |
| F5-TTS | vocoder W4 g128 GPTQ | 36 | 4.47 [4.19, 4.72] | -0.09 | 4.40 |
| F5-TTS | vocoder W4 per-channel | 36 | 3.47 [3.17, 3.75] | -1.09 | 3.66 |
| F5-TTS | W4 all | 36 | 2.72 [2.42, 3.03] | -1.84 | 3.21 |
| Kyutai | fp | 36 | 4.14 [3.83, 4.42] | +0.00 | 4.17 |
| Kyutai | depth transformer W4 g128 GPTQ | 36 | 4.28 [3.94, 4.58] | +0.14 | 4.16 |
| Kyutai | recipe depth transformer and codec W8 | 36 | 4.14 [3.75, 4.47] | +0.00 | 3.83 |
| Kyutai | depth transformer W4 (collapse) | 36 | 1.00 [1.00, 1.00] | -3.14 | 1.24 |
| Chatterbox | fp | 36 | 4.64 [4.44, 4.81] | +0.00 | 4.38 |
| Chatterbox | recipe T3 W4, S3Gen W8 | 36 | 4.44 [4.14, 4.69] | -0.19 | 4.43 |
| Chatterbox | flow decoder W4 | 36 | 2.44 [2.17, 2.72] | -2.19 | 2.36 |
| Chatterbox | W4 all (collapse) | 36 | 1.78 [1.56, 2.00] | -2.86 | 1.37 |
| VoxCPM | fp | 36 | 4.00 [3.69, 4.28] | +0.00 | 4.08 |
| VoxCPM | recipe DiT and VAE W8, rest W4 g128 | 36 | 3.72 [3.44, 4.00] | -0.28 | 3.01 |
| VoxCPM | DiT W4 g128 GPTQ | 36 | 3.47 [3.17, 3.78] | -0.53 | 3.71 |
| VoxCPM | DiT W4 (collapse) | 36 | 1.94 [1.69, 2.19] | -2.06 | 1.25 |
| Orpheus | fp | 36 | 3.69 [3.33, 4.03] | +0.00 | 4.15 |
| Orpheus | real int4 LM | 36 | 3.92 [3.61, 4.19] | +0.22 | 4.30 |
| Orpheus | W4 all | 36 | 3.39 [3.03, 3.72] | -0.31 | 3.89 |

Rank agreement of condition MOS with condition UTMOS (Spearman, per model): Chatterbox 0.80, F5-TTS 1.00, Kokoro -0.50, Kyutai 0.63, OmniVoice 1.00, Orpheus 1.00, Supertonic 0.90, VoxCPM 0.80

## Part B: CMOS, candidate minus fp (-3 ... +3), same sentence

| model | candidate | n | CMOS [95%] | same or better | sign test p |
|---|---|---|---|---|---|
| Chatterbox | recipe T3 W4, S3Gen W8 | 24 | -0.17 [-0.50, +0.21] | 75% | 0.12 |
| F5-TTS | vocoder W4 g128 GPTQ | 24 | -0.21 [-0.54, +0.08] | 79% | 0.45 |
| Kokoro | real int8 all | 24 | +0.04 [-0.08, +0.21] | 96% | 1.00 |
| Kyutai | depth transformer W4 g128 GPTQ | 24 | +0.50 [+0.00, +1.00] | 75% | 0.24 |
| OmniVoice | real int4 LM | 24 | -1.00 [-1.50, -0.46] | 42% | 0.00 |
| OmniVoice | recipe LM W4 g128, head W8 | 24 | -0.71 [-1.29, -0.12] | 33% | 0.03 |
| Orpheus | real int4 LM | 24 | +0.21 [-0.38, +0.79] | 58% | 0.83 |
| Supertonic | real int4 MatMulNBits, vocoder fp | 24 | -0.12 [-0.38, +0.12] | 71% | 0.55 |
| Supertonic | recipe W4 g128, vocoder fp | 24 | -0.08 [-0.58, +0.46] | 50% | 0.36 |
| VoxCPM | recipe DiT and VAE W8, rest W4 g128 | 24 | -1.21 [-1.62, -0.75] | 17% | 0.00 |
