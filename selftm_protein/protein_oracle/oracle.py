"""Oracle ddG của DRAKES (drakes_protein/protein_oracle/orc_utils.py) viết lại THUẦN torch: dùng chung bộ mã hoá
   FMIF, gộp trung bình h_V theo vị trí hợp lệ rồi qua MLP -> MỘT số mỗi protein. Hai bản: 'ft' (reward huấn
   luyện, HỘP ĐEN) và 'eval' (báo cáo). Trọng số: dataloader_proteindpo.py."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fmif.model import FMIF


class FOracle(FMIF):
    """Oracle ddG: cùng xương sống, đầu ra MỘT số cho mỗi protein. Thứ tự ĐÚNG theo mã gốc (orc_utils.py):
       GỘP TRUNG BÌNH h_V theo vị trí hợp lệ TRƯỚC, rồi mới qua MLP [Linear(128,128), ReLU, Linear(128,1)].
       (Bản đầu của tôi cho MLP chạy từng vị trí rồi mới gộp -> Pred-ddG −2.10 thay vì −0.473.)"""

    def __init__(s, **kw):
        super().__init__(**kw)
        del s.W_out
        s.W_out_mlp = nn.ModuleList([nn.Linear(s.hidden_dim, s.hidden_dim, True), nn.ReLU(),
                                     nn.Linear(s.hidden_dim, 1, True)])

    def score(s, X, S, mask, residue_idx):
        h_V, h_E, E_idx = s.encode(X, mask, residue_idx)
        h = s.dec_body(h_V, h_E, E_idx, S, mask) * mask.unsqueeze(-1)
        v = h.sum(1) / mask.sum(1).unsqueeze(-1).clamp(min=1.0)
        for layer in s.W_out_mlp:
            v = layer(v)
        return v.squeeze(-1)
