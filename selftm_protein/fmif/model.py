"""Kiến trúc ProteinMPNN-FMIF của DRAKES (drakes_protein/fmif/model_utils.py; ProteinMPNN của Dauparas et al. 2022,
   biến thể flow-matching của Campbell & Yim — MIT License) viết lại THUẦN torch và đối chiếu từng bước với mã gốc.
   Trọng số: dataloader_proteindpo.py. Lớp bọc giao diện net(c, x) (FPolicy) ở finetune_selftm.py."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

F_MASK, F_VOCAB = 21, 22     # 21 chữ (20 acid amin + X) + MASK (= F_MASK, F_VOCAB của finetune_selftm.py)


# ---------------------------- kiến trúc ProteinMPNN-FMIF -----------------------------
def gather_edges(edges, neighbor_idx):
    """edges [B,N,N,C], neighbor_idx [B,N,K] -> [B,N,K,C]"""
    return torch.gather(edges, 2, neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1)))


def gather_nodes(nodes, neighbor_idx):
    """nodes [B,N,C], neighbor_idx [B,N,K] -> [B,N,K,C]"""
    idx = neighbor_idx.reshape(neighbor_idx.shape[0], -1).unsqueeze(-1).expand(-1, -1, nodes.size(2))
    return torch.gather(nodes, 1, idx).reshape(list(neighbor_idx.shape)[:3] + [-1])


def cat_neighbors_nodes(h_nodes, h_neighbors, E_idx):
    return torch.cat([h_neighbors, gather_nodes(h_nodes, E_idx)], -1)


class PWFF(nn.Module):
    def __init__(s, nh, nff):
        super().__init__()
        s.W_in, s.W_out, s.act = nn.Linear(nh, nff, bias=True), nn.Linear(nff, nh, bias=True), nn.GELU()

    def forward(s, h):
        return s.W_out(s.act(s.W_in(h)))


class EncLayer(nn.Module):
    def __init__(s, nh, nin, dropout=0.0, scale=30):
        super().__init__()
        s.scale = scale
        s.norm1, s.norm2, s.norm3 = (nn.LayerNorm(nh) for _ in range(3))
        s.dropout1, s.dropout2, s.dropout3 = (nn.Dropout(dropout) for _ in range(3))
        s.W1, s.W2, s.W3 = nn.Linear(nh + nin, nh, True), nn.Linear(nh, nh, True), nn.Linear(nh, nh, True)
        s.W11, s.W12, s.W13 = nn.Linear(nh + nin, nh, True), nn.Linear(nh, nh, True), nn.Linear(nh, nh, True)
        s.act = nn.GELU()
        s.dense = PWFF(nh, nh * 4)

    def forward(s, h_V, h_E, E_idx, mask_V=None, mask_attend=None):
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_EV = torch.cat([h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1), h_EV], -1)
        h_m = s.W3(s.act(s.W2(s.act(s.W1(h_EV)))))
        if mask_attend is not None:
            h_m = mask_attend.unsqueeze(-1) * h_m
        h_V = s.norm1(h_V + s.dropout1(torch.sum(h_m, -2) / s.scale))
        h_V = s.norm2(h_V + s.dropout2(s.dense(h_V)))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_EV = torch.cat([h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1), h_EV], -1)
        h_E = s.norm3(h_E + s.dropout3(s.W13(s.act(s.W12(s.act(s.W11(h_EV)))))))
        return h_V, h_E


class DecLayer(nn.Module):
    def __init__(s, nh, nin, dropout=0.0, scale=30):
        super().__init__()
        s.scale = scale
        s.norm1, s.norm2 = nn.LayerNorm(nh), nn.LayerNorm(nh)
        s.dropout1, s.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)
        s.W1, s.W2, s.W3 = nn.Linear(nh + nin, nh, True), nn.Linear(nh, nh, True), nn.Linear(nh, nh, True)
        s.act = nn.GELU()
        s.dense = PWFF(nh, nh * 4)

    def forward(s, h_V, h_E, mask_V=None, mask_attend=None):
        h_EV = torch.cat([h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1), h_E], -1)
        h_m = s.W3(s.act(s.W2(s.act(s.W1(h_EV)))))
        if mask_attend is not None:
            h_m = mask_attend.unsqueeze(-1) * h_m
        h_V = s.norm1(h_V + s.dropout1(torch.sum(h_m, -2) / s.scale))
        h_V = s.norm2(h_V + s.dropout2(s.dense(h_V)))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        return h_V


class PosEnc(nn.Module):
    def __init__(s, num_embeddings, max_relative_feature=32):
        super().__init__()
        s.num_embeddings, s.max_relative_feature = num_embeddings, max_relative_feature
        s.linear = nn.Linear(2 * max_relative_feature + 1 + 1, num_embeddings)

    def forward(s, offset, mask):
        d = torch.clip(offset + s.max_relative_feature, 0, 2 * s.max_relative_feature) * mask + \
            (1 - mask) * (2 * s.max_relative_feature + 1)
        return s.linear(F.one_hot(d.long(), 2 * s.max_relative_feature + 1 + 1).float())


#  THỨ TỰ 25 khối RBF — lấy ĐÚNG theo mã gốc (fmif/model_utils.py ProteinFeatures.forward). Thứ tự này KHÔNG phải
#  tích Descartes 5×5 theo hàng: nếu xếp sai thì 400/416 chiều đầu vào của edge_embedding bị hoán vị -> trọng số
#  nạp được strict=True nhưng mô hình cho đầu ra gần như ngẫu nhiên (đã đo: seq-recovery 6.1% thay vì 44.3%).
F_RBF_ORDER = (("Ca", "Ca"), ("N", "N"), ("C", "C"), ("O", "O"), ("Cb", "Cb"), ("Ca", "N"), ("Ca", "C"), ("Ca", "O"),
               ("Ca", "Cb"), ("N", "C"), ("N", "O"), ("N", "Cb"), ("Cb", "C"), ("Cb", "O"), ("O", "C"), ("N", "Ca"),
               ("C", "Ca"), ("O", "Ca"), ("Cb", "Ca"), ("C", "N"), ("O", "N"), ("Cb", "N"), ("C", "Cb"), ("O", "Cb"),
               ("C", "O"))


class ProteinFeatures(nn.Module):
    def __init__(s, edge_features, node_features, num_positional_embeddings=16, num_rbf=16, top_k=30, augment_eps=0.0):
        super().__init__()
        s.edge_features, s.node_features = edge_features, node_features
        s.top_k, s.augment_eps, s.num_rbf = top_k, augment_eps, num_rbf
        s.embeddings = PosEnc(num_positional_embeddings)
        s.edge_embedding = nn.Linear(num_positional_embeddings + num_rbf * 25, edge_features, bias=False)
        s.norm_edges = nn.LayerNorm(edge_features)

    def _dist(s, X, mask, eps=1e-6):
        mask_2D = mask.unsqueeze(1) * mask.unsqueeze(2)
        D = mask_2D * torch.sqrt(torch.sum((X.unsqueeze(1) - X.unsqueeze(2)) ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1.0 - mask_2D) * (D_max + 1.0)      # vị trí ĐỆM bị đẩy xuống cuối -> không bao giờ là láng giềng
        return torch.topk(D_adjust, min(s.top_k, X.shape[1]), dim=-1, largest=False)

    def _rbf(s, D):
        D_mu = torch.linspace(2.0, 22.0, s.num_rbf, device=D.device).view(1, 1, 1, -1)
        return torch.exp(-((D.unsqueeze(-1) - D_mu) / ((22.0 - 2.0) / s.num_rbf)) ** 2)

    def _get_rbf(s, A, B, E_idx):
        D = torch.sqrt(torch.sum((A.unsqueeze(-2) - B.unsqueeze(-3)) ** 2, -1) + 1e-6)
        return s._rbf(gather_edges(D.unsqueeze(-1), E_idx)[:, :, :, 0])

    def forward(s, X, mask, residue_idx, chain_labels=None):
        if s.augment_eps > 0 and s.training:
            X = X + s.augment_eps * torch.randn_like(X)
        b = X[:, :, 1, :] - X[:, :, 0, :]
        c = X[:, :, 2, :] - X[:, :, 1, :]
        Cb = -0.58273431 * torch.cross(b, c, dim=-1) + 0.56802827 * b - 0.54067466 * c + X[:, :, 1, :]
        Ca, N, C, O = X[:, :, 1, :], X[:, :, 0, :], X[:, :, 2, :], X[:, :, 3, :]
        D_nb, E_idx = s._dist(Ca, mask)
        pts = {"N": N, "Ca": Ca, "C": C, "O": O, "Cb": Cb}
        RBF = torch.cat([s._rbf(D_nb)] + [s._get_rbf(pts[i], pts[j], E_idx) for i, j in F_RBF_ORDER[1:]], -1)
        offset = residue_idx.unsqueeze(-1) - residue_idx.unsqueeze(-2)
        offset = gather_edges(offset.unsqueeze(-1), E_idx)[:, :, :, 0]
        if chain_labels is None:
            d_chains = torch.ones_like(offset)
        else:
            same = (chain_labels.unsqueeze(-1) == chain_labels.unsqueeze(-2)).long()
            d_chains = gather_edges(same.unsqueeze(-1), E_idx)[:, :, :, 0]
        E = torch.cat((s.embeddings(offset.long(), d_chains), RBF), -1)
        return s.norm_edges(s.edge_embedding(E)), E_idx


class FMIF(nn.Module):
    """Inverse folding kiểu masked diffusion: bộ giải mã KHÔNG tự hồi quy, điều kiện trên chuỗi đang bị che."""

    def __init__(s, num_letters=F_VOCAB, hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3, vocab=F_VOCAB,
                 k_neighbors=30, augment_eps=0.0, dropout=0.0, has_w_s_ft=False):
        super().__init__()
        s.hidden_dim, s.vocab = hidden_dim, vocab
        s.features = ProteinFeatures(hidden_dim, hidden_dim, top_k=k_neighbors, augment_eps=augment_eps)
        s.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)
        s.W_s = nn.Embedding(vocab, hidden_dim)
        s.encoder_layers = nn.ModuleList([EncLayer(hidden_dim, hidden_dim * 2, dropout) for _ in range(num_encoder_layers)])
        s.decoder_layers = nn.ModuleList([DecLayer(hidden_dim, hidden_dim * 3, dropout) for _ in range(num_decoder_layers)])
        s.W_out = nn.Linear(hidden_dim, num_letters, bias=True)
        if has_w_s_ft:
            #  Checkpoint DRAKES có thêm W_s_ft (Linear 22 -> 128, không bias): embedding thứ hai nhận ONE-HOT MỀM
            #  (Gumbel-softmax) cho đường khả vi của chính họ. Ở đây ta luôn đưa CHỈ SỐ cứng vào nên dùng W_s —
            #  đúng như mã gốc: W_s_ft chỉ được gọi khi S.ndim > 2.
            s.W_s_ft = nn.Linear(vocab, hidden_dim, bias=False)

    def encode(s, X, mask, residue_idx, chain_labels=None):
        E, E_idx = s.features(X, mask, residue_idx, chain_labels)
        h_V = torch.zeros((E.shape[0], E.shape[1], s.hidden_dim), device=E.device, dtype=E.dtype)
        h_E = s.W_e(E)
        ma = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1) * mask.unsqueeze(-1)
        for layer in s.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, ma)
        return h_V, h_E, E_idx

    def dec_body(s, h_V, h_E, E_idx, S, mask):
        """Y HỆT mã gốc: h_ES tính MỘT LẦN; MỖI lớp decoder tính lại h_ESV từ h_V ĐÃ CẬP NHẬT, nhân mask_1D
           (KHÔNG truyền mask_attend). Hai sai lệch ở bản đầu của tôi — (a) tính h_ESV một lần ngoài vòng lặp,
           (b) truyền mask_attend — mỗi cái đều cho đầu ra gần như ngẫu nhiên nhưng vẫn nạp được strict=True."""
        h_ES = cat_neighbors_nodes(s.W_s(S), h_E, E_idx)
        m1 = mask.view(mask.shape[0], mask.shape[1], 1, 1)
        h = h_V
        for layer in s.decoder_layers:
            h = layer(h, cat_neighbors_nodes(h, h_ES, E_idx) * m1, mask)
        return h

    def decode(s, h_V, h_E, E_idx, S, mask):
        return s.W_out(s.dec_body(h_V, h_E, E_idx, S, mask))
