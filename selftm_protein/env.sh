#!/usr/bin/env bash
#  Thư viện cho benchmark protein. torch bản CUDA: xem https://pytorch.org/get-started/locally/
#  transformers chỉ cần cho giai đoạn phụ scRMSD (ESMFold ~2,6 GB); bỏ qua thì F_SCRMSD tự tắt.
set -e
pip install -U torch numpy pandas matplotlib
pip install -U transformers        # scRMSD (ESMFold); không cần openfold / biên dịch CUDA
