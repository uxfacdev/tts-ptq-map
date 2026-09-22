# GPU box image for calibration + CUDA-side measurement.
ARG NGC_TAG=25.08-py3
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}

WORKDIR /work
ENV PYTHONUNBUFFERED=1 HF_HOME=/work/.hf_cache

RUN pip install --no-cache-dir \
      gptqmodel llmcompressor \
      omnivoice==0.2.1 \
      faster-whisper jiwer whisper-normalizer \
      librosa soundfile safetensors \
      nvidia-ml-py

# Sanity gate at build time: fail early if torch lost CUDA.
RUN python -c "import torch; assert torch.version.cuda, 'no CUDA in torch'; print('cuda', torch.version.cuda)"

CMD ["/bin/bash"]
