# Models, components, and quantization settings

A summary of the evaluation cases of the paper "Same Bit Width, Different Outcomes: Post-Training Quantization of
Text-to-Speech Across Architectures". Each quantized condition is compared with the same model at its native
floating-point precision (fp) on the same platform, with the same sentences, seeds, and number of sampling steps.

## Models

| Model | Role | Architecture class | Components quantized separately (runner scope names) | fp precision | Languages |
|---|---|---|---|---|---|
| Supertonic V3 (99M) | core | flow matching with a vocoder (ONNX) | text_encoder, duration_predictor, vector_estimator (flow estimator), vocoder | fp32 | English, Korean |
| OmniVoice (0.6B) | core | masked-diffusion language model (LM) with a token head and a codec decoder | lm, head, proj, codec | fp16 | English, Korean |
| Kokoro (82M) | core | feedforward (ISTFTNet decoder) | text, predictor, decoder, nodecoder | fp32 | English |
| F5-TTS | replication | flow-matching diffusion transformer (DiT) with a Vocos vocoder | dit, attn, ffn, text_embed, vocoder | fp32 | English |
| StyleTTS 2 | replication | feedforward (ISTFTNet decoder) | text_encoder, bert, predictor, diffusion, decoder, nodecoder | fp32 | English |
| MMS-TTS | replication | feedforward (VITS with a HiFi-GAN decoder) | text_encoder, flow, duration, decoder, nodecoder | fp32 | English, Korean |
| Zonos | replication | autoregressive codec-token LM (DAC codec) | lm, heads, cond, codec, nocodec, nolm | bf16 backbone | English |
| Dia | replication | autoregressive codec-token LM (DAC codec) | encoder, lm, codec, nocodec, nolm | fp16 | English |
| Orpheus | replication | autoregressive codec-token LM (SNAC codec) | lm, lm_head, codec, nocodec | bf16 | English |
| Kyutai TTS | replication | autoregressive codec-token LM with a depth transformer (Mimi codec) | lm, depformer, heads, codec, nocodec, nodepformer | bf16 | English |
| CSM-1B | replication | autoregressive codec-token LM with a depth decoder (Mimi codec) | lm, depth, codec, nocodec | bf16 | English |
| Chatterbox | held out, quantized blind | Llama backbone T3 (503M), flow-matching decoder S3Gen (112M), HiFT vocoder (21M) | lm, lm_heads, t3, flow, vocoder, s3gen | fp32 | English |
| VoxCPM-0.5B | held out, quantized blind | MiniCPM-4 LM (434M), residual acoustic LM (90M), local encoder (60M), local DiT (64M), audio VAE decoder (75M) | lm, reslm, encoder, dit, vae, proj | bf16 | English |

Scope names starting with `no` quantize everything except that component. Every runner also accepts `all` (the
whole model) and, where implemented, `mixed` (a bit width per component).

## Evaluation cases

Number of run records released in `runs/` per model and kind of condition. A condition is one model with one
quantization setting, scored against its fp baseline; each has its own run directory. Component ablations include
the runs that quantize everything except one component. Chatterbox and VoxCPM were quantized blind, after the
procedure of the paper was fixed.

| Model | fp baselines | whole model, weight bits and granularity | component ablations | mixed precision | GPTQ / activation-aware scaling | activations (A8, simulated) | real int8 | real int4 | total | languages | NFE values |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Supertonic V3 | 5 | 8 | 4 | 1 | - | 5 | 5 | 2 | 30 | English, Korean | 4, 8, 12 |
| OmniVoice | 7 | 8 | 8 | 1 | 3 | 3 | 1 | 2 | 33 | English, Korean | 4, 8, 16, 32 |
| Kokoro | 2 | 5 | 3 | - | - | 2 | 1 | - | 13 | English | not applicable |
| F5-TTS | 1 | 4 | 3 | - | 4 | 1 | - | - | 13 | English | 32 |
| StyleTTS 2 | 1 | 4 | 3 | - | - | 1 | - | - | 9 | English | model default |
| MMS-TTS | 2 | 8 | 6 | - | - | - | - | - | 16 | English, Korean | not applicable |
| Zonos | 1 | 4 | 2 | - | - | 1 | - | - | 8 | English | model default |
| Dia | 1 | 4 | 2 | - | - | 1 | - | - | 8 | English | model default |
| Orpheus | 1 | 4 | 3 | - | - | - | - | 1 | 9 | English | model default |
| Kyutai TTS | 1 | 4 | 6 | - | 4 | 1 | - | 1 | 17 | English | model default |
| CSM-1B | 1 | 4 | 3 | - | - | 2 | - | 1 | 11 | English | model default |
| Chatterbox | 1 | 3 | 4 | 1 | - | - | - | 1 | 10 | English | model default |
| VoxCPM-0.5B | 1 | 3 | 5 | 1 | 3 | - | - | 1 | 14 | English | model default |
| all | 25 | 63 | 52 | 4 | 14 | 17 | 7 | 9 | 191 | | |

`results/RESULTS.md` maps each number in the paper to its run.

## Platforms and sampling steps

| Model | fp baseline platform | Sampling steps (NFE) |
|---|---|---|
| Supertonic V3 | ONNX Runtime, CPU, fp32 | 8 (default), swept over 4, 8, 12 |
| OmniVoice | PyTorch, Apple Metal, fp16, and PyTorch CUDA fp16 for the component ablations | 32 (default), swept over 4, 8, 16, 32 |
| Kokoro | PyTorch, x86 CPU, fp32 | not applicable |
| Replication and held-out models | PyTorch CUDA, NVIDIA RTX PRO 6000 | model default (F5-TTS 32) |

## Quantization settings

| Setting | Values | Applied to |
|---|---|---|
| Weight quantizer | symmetric round-to-nearest (RTN), scale = max abs weight / (2^(b-1) - 1), 16-bit scale factors | linear and convolution weights; biases, embeddings, and normalization parameters stay in fp |
| Weight bit width | 8, 6, 4 | whole model, single components, mixed-precision combinations |
| Weight scale granularity | per tensor, per output channel (default), per group of 128 weights within a channel (group:128); group:32 on one component | all weight-only conditions |
| Calibrated weight PTQ | per-layer GPTQ, activation-aware weight scaling (strength alpha swept) | one component at a time; 64 FLORES-200 dev sentences synthesized by the fp model (64 English plus 64 Korean for OmniVoice) |
| Activation quantization (simulated, dynamic 8-bit, A8) | per tensor, per channel (per input feature over all time steps), per token (per time step) | W8 per-channel weights and the W4 group:128 configurations; component-only A8 on the most sensitive parts |
| Real int8 execution | ONNX Runtime dynamic int8 (all operators, vocoder excluded, or MatMul only); PyTorch dynamic int8; torchao int8 weight-only and W8A8 (compiled) | Supertonic, Kokoro (CPU); Orpheus LM, OmniVoice LM (GPU) |
| Real int4 execution | ONNX Runtime MatMulNBits (block size 128); torchao int4 weight-only (group 128, bf16 operands) | Supertonic (CPU); the LMs of OmniVoice, Orpheus, Kyutai, CSM, Chatterbox, VoxCPM (GPU) |

Simulated conditions dequantize the weights before execution and measure quality only. Real execution conditions
measure quality and system cost.

## Quality and system measurements

| Measurement | Definition |
|---|---|
| Naturalness | UTMOS (predicted MOS, English); NISQA-TTS and DNSMOS P.835 as secondary proxies |
| Intelligibility | faster-whisper large-v3 transcription; per-utterance mean WER (English), CER (Korean) |
| Sentences | 200 frozen FLORES-200 devtest sentences per language, fixed per-utterance seeds |
| Intervals | paired 95% bootstrap over sentences, 10,000 resamples |
| Quality-preserving rule | paired Delta UTMOS interval within [-0.05, 0.05] and upper endpoint of the paired Delta WER interval at most 0.01, against the fp baseline, unrounded |
| CPU system cost | Mac mini M4 Pro, 4 threads, 20 sentences, 5 repeats: real-time factor (RTF), peak resident set size, whole-chip energy above idle per second of audio |
| GPU system cost | A100, L4, RTX PRO 6000, compiled execution: RTF and NVML device energy per second of audio |

Each run directory under `runs/` records the exact quantization specification (`quant_report.json`), the settings
and versions (`meta.json`), and the per-utterance scores.
