#!/usr/bin/env bash
#  Thư viện cho benchmark GSM8K. torch bản CUDA: xem https://pytorch.org/get-started/locally/
#  Kiểm GPU: python -c "import torch; print(torch.cuda.is_available())"
set -e
pip install -U torch numpy pandas matplotlib
pip install -U transformers huggingface_hub safetensors
