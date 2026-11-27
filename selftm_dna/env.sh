#!/usr/bin/env bash
#  Thư viện cho benchmark DNA. torch bản CUDA: chọn lệnh ở https://pytorch.org/get-started/locally/
#  (bản `pip install torch` mặc định trên Windows là bản CPU, sẽ KHÔNG thấy GPU).
set -e
pip install -U torch numpy pandas matplotlib
