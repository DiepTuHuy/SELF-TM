# =============================================================================
#  SELF-TM — bài protein của DRAKES: inverse folding (thiết kế chuỗi từ xương sống; reward = oracle ddG 'ft', HỘP ĐEN). Đợt: s2p.
#  MỘT FILE cố định thay cho 6 file selftm_s2p_file{0..5}.py + GOP_selftm_s2p.py (vốn chỉ khác dòng SHARD / MAX_PRIO):
#     account k (k = 0 … 5):     python finetune_selftm.py --shard k
#     gộp kết quả mọi account:   python finetune_selftm.py --merge --results-dir <thư mục chứa results*.jsonl>
#  Dữ liệu: dataloader_proteindpo.py (~105 MB, tự tải phần thiếu). Kết quả: outputs/hupo_results_s2p[_s<k>]/. Xem README.md.
#  Ghi chú bên dưới là nhật ký thí nghiệm của các đợt trước (f1, …), giữ nguyên văn.
#
#  ---- BÀI TOÁN ----
#   Dữ liệu ProteinDPO của DRAKES: 339 xương sống HUẤN LUYỆN + 10 valid + 12 TEST (wild-type), dài 33–74 acid amin.
#   π_old = ProteinMPNN-FMIF pretrained của DRAKES (masked/flow-matching inverse folding; mã gốc MIT của
#   Campbell & Yim, kiến trúc ProteinMPNN của Dauparas et al. 2022).
#   reward = oracle ddG 'ft' (độ bền nhiệt động, kcal/mol) — HỘP ĐEN: KHÔNG ai được dùng gradient của nó.
#   Báo cáo = oracle ddG 'eval' (huấn luyện trên tập khác) -> Pred-ddG, Y HỆT cách DRAKES chống hack reward.
#   Đích vẫn là π* ∝ π_old · e^{Q/λ} với MỖI xương sống; huấn luyện CHỈ trên 339 xương sống train, đánh giá
#   LUÔN trên 12 xương sống test (không bao giờ huấn luyện trên chúng) -> đúng giao thức của DRAKES.
#
#  ---- VÌ SAO CÓ ĐỢT NÀY ----
#   Phần DNA (d1→p2) và phần bài nhỏ (s3/p1s) đã xong. Cái còn thiếu của paper là bằng chứng rằng lợi thế của
#   SELF-TM KHÔNG phụ thuộc một modality: cần một bài (a) khác hẳn về cấu trúc — CÓ ĐIỀU KIỆN trên xương sống,
#   chiều dài thay đổi, bảng chữ 21 thay vì 4; (b) có mô hình tiền huấn luyện + oracle công bố để KIỂM được
#   pipeline; (c) có baseline công bố (DRAKES) để đặt mốc. Bài inverse folding của DRAKES đáp ứng cả ba.
#
#  ---- LUẬT CHỐT TRƯỚC KHI CHẠY (không đổi sau khi thấy kết quả) ----
#   • SÁU họ, mỗi họ 3 cấu hình, 2 λ ∈ {0.1, 0.2}, 5 seed. Ngân sách Y HỆT nhau: 96k lần gọi reward hộp đen
#     (750 lô × 128 mẫu) — ĐÚNG bằng ngân sách của bài DNA.
#   • VÌ SAO vẫn là λ ∈ {0.1, 0.2} như bài DNA: độ tắt (tilt) e^{Q/λ} phụ thuộc BIÊN ĐỘ reward, và hai bài
#     có biên độ gần nhau — DNA (oracle ft) ≈ 0…8, protein (ddG, kcal/mol) ≈ −3…+3. Nên cùng λ cho cùng mức
#     khó. J của đích tối ưu là λ·log E_{π_old}[e^{Q/λ}] ≥ E_{π_old}[Q] với MỌI λ, nên λ nào cũng cho một
#     phép so có nghĩa; λ chỉ quyết định đích nằm xa π_old bao nhiêu. Chốt TRƯỚC, không chỉnh theo kết quả.
#   • LƯỚI của mỗi họ = 3 giá trị GIỮA của lưới chính họ đó ở p1/p2, bỏ giá trị đã HỎNG HẲN trên DNA
#     (PPO/WDCE lr3e-4: J < 0 ở mọi λ; SELF α=.75: kém nhất; DTM s1 và biến thể lr của DMPO là nấc THỨ TƯ
#     thêm sau). Luật này áp ĐỐI XỨNG cho cả 6 họ và đặt lưới vào VÙNG GIỮA nên không họ nào thắng ở MÉP.
#   • CHỌN mỗi họ = J_low TB cao nhất trên TUNE_SEEDS (0, 1), RIÊNG từng λ. SO chỉ trên TEST_SEEDS (2, 3, 4).
#   • Ô ✓/≈/✗: ✓ = TB tốt hơn CẢ NĂM đối thủ đã chọn VÀ cách đối thủ mạnh nhất ≥ 1 sai số chuẩn ghép cặp.
#   • Thước đo CHÍNH: J_low ở 2 λ (2 ô). PHỤ: reward ở CÙNG ngân sách KL, Pred-ddG, %(ddG>0), seq-recovery,
#     KL_path, App-Log-Lik, và scRMSD nếu ESMFold chạy được (xem dưới).
#   • >>> ĐIỂM DỪNG: DÙ KẾT QUẢ RA SAO, KHÔNG thêm biến thể phương pháp, KHÔNG thêm λ, KHÔNG mở rộng lưới.
#     Ô nào ≈ hoặc ✗ thì viết thành HẠN CHẾ trong paper. Phần thực nghiệm KẾT THÚC ở đây. <<<
#
#  ---- KIỂM PIPELINE (bắt buộc, chạy ở ưu tiên 1 trước mọi job huấn luyện) ----
#   Ba job REF:*@fm dùng bộ lấy mẫu flow-matching CHÍNH THỨC của DRAKES (50 bước, min_t=1e-2, temp=0.1,
#   12 protein × 128 chuỗi) và so với Bảng 2 của DRAKES. Trước khi phát hành file này, pipeline đã được tái tạo
#   CỤC BỘ trên CPU với trọng số thật của tác giả:
#        pretrained : Pred-ddG −0.473 (công bố −0.544) | %(ddG>0) 38.2% (36.6%) | seq-recovery 44.3% (44%)
#        DRAKES     : Pred-ddG +1.109 (công bố +1.095) | %(ddG>0) 86.9% (86.4%)
#   Bốn chỗ ĐÃ SAI và đã sửa khi đối chiếu mã gốc (mỗi chỗ đều nạp được strict=True nhưng cho kết quả rác, nên
#   bắt buộc phải đối chiếu từng bước — ghi ở đây để không ai lặp lại):
#     (1) thứ tự 25 khối RBF của ProteinFeatures KHÔNG phải tích Descartes 5×5 theo hàng;
#     (2) decoder phải TÍNH LẠI đặc trưng láng giềng Ở MỖI LỚP từ h_V đã cập nhật (không tính một lần ngoài vòng);
#     (3) decoder nhân mask_1D, KHÔNG truyền mask_attend;
#     (4) oracle GỘP TRUNG BÌNH theo vị trí TRƯỚC rồi mới qua MLP (không phải MLP từng vị trí rồi gộp).
#   Sai (1)+(2)+(3) cho seq-recovery 6.1% thay vì 44.3%; sai (4) cho Pred-ddG −2.10 thay vì −0.473.
#
#  ---- CHIỀU DÀI THAY ĐỔI: CÁCH LÀM CHO LÕI THUẬT TOÁN KHÔNG PHẢI ĐỔI MỘT DÒNG ----
#   Mọi protein được ĐỆM tới F_K = 80 (dài nhất thật 74; mã gốc dùng max_len = 75). Ở vị trí đệm, chính sách bị
#   ÉP thành khối xác suất 1 tại token 0 -> log-prob = 0 CHÍNH XÁC, nên KL_path, trọng số đường ρ, số hạng ELBO
#   và gradient ở đó đều bằng 0: đệm hoàn toàn TRƠ, không phải xấp xỉ. Đệm cũng không ảnh hưởng vị trí thật vì
#   mọi protein có L ≥ 33 > k_neighbors = 30 và _dist đẩy đệm xuống cuối -> không vị trí thật nào có láng giềng
#   đệm. Nhờ vậy phần ƯỚC LƯỢNG + 6 họ proj_* được giữ NGUYÊN VĂN (byte-for-byte) từ p1/p2: số của bài protein
#   và bài DNA đến từ CÙNG MỘT đoạn mã.
#
#  ---- NHẬT KÝ ĐỔI LUẬT (tiếp từ p2) ----
#   f1-1 Thêm bài thực nghiệm thứ ba (protein inverse folding). Lý do: paper cần bằng chứng không phụ thuộc
#        modality, và đây là bài CÓ ĐIỀU KIỆN đầu tiên (xương sống) — chỗ mà bước mirror có nhiều việc nhất.
#        Chốt TRƯỚC khi chạy. KHÔNG đổi phương pháp, chỉ đổi bài.
#   f1-2 2 λ (không phải 3 như DNA) và 3 cấu hình/họ (không phải 4). Lý do: ngân sách GPU — 6 họ × 3 × 2 λ ×
#        5 seed = 180 job đã là 16 acc × ~9 giờ. Áp ĐỐI XỨNG cho cả 6 họ. Chốt TRƯỚC.
#        (Nếu acc nào in "BỎ QUA …" ở cuối log vì hết giờ: chạy LẠI ĐÚNG file đó một phiên nữa — RESUME đọc
#         results.jsonl cũ nếu bạn gắn nó làm input, hoặc cứ để nó chạy tiếp phần còn thiếu.)
#   f1-3 Lưới mỗi họ lấy 3 giá trị GIỮA của lưới p1/p2 (luật ở trên) thay vì quét lại từ đầu. Lý do: tránh lặp
#        lại lỗi của p1 (α thắng ở MÉP lưới -> phải chạy thêm p2). Áp ĐỐI XỨNG. Chốt TRƯỚC.
#   f1-4 TẮT dropout (0.1 -> 0) và nhiễu toạ độ augment_eps (0.1 -> 0) cho MỌI họ. Lý do: lõi thuật toán cần
#        log-xác suất TÁI LẬP ĐƯỢC tại cùng một trạng thái (trọng số đường ρ và control variate dùng ảnh chụp
#        log π_θ̄ lúc sinh); dropout làm hai lần gọi khác nhau. Hai lớp này KHÔNG có tham số nên trọng số vẫn
#        nạp strict=True. Áp cho CẢ 6 họ và cho CẢ các mốc REF -> không thiên vị ai. Chốt TRƯỚC.
#   f1-5 F_NCTX = 4 xương sống × F_M = 32 chuỗi = 128 mẫu/lô (bài DNA: 1 ngữ cảnh × 128). Lý do: bài này CÓ
#        điều kiện nên một lô phải thấy nhiều xương sống; 32 mẫu/ngữ cảnh là mức tối thiểu để tự chuẩn hoá
#        (SNIS) còn nghĩa. M nhỏ hơn làm trọng số dễ suy biến hơn — đây là phép thử THẬT cho Định lý 4 (chặn
#        dưới ESS có α ở số mũ). Áp Y HỆT cho cả 6 họ (PPO: ppo_b = 4, ppo_m = 32). Chốt TRƯỚC.
#   f1-7 n_sub = 6 (bài DNA: 8). Lý do: đặt sao cho TỈ LỆ bước/đường được lấy mẫu mỗi epoch bằng bài DNA
#        (8/50 = 16% -> 6/40 = 15%), và tỉ lệ VỊ TRÍ được lấy mẫu cũng khớp (15% vs 16%). Áp Y HỆT cho cả
#        6 họ. Chốt TRƯỚC. (Nếu lấy 8 thì tỉ lệ thành 20% — ưu ái các họ dùng nhãn theo bước.)
#   f1-6 scRMSD (cần ESMFold ~2,6 GB) chạy như GIAI ĐOẠN PHỤ sau khi mọi job đã xong và kết quả đã ghi ra đĩa,
#        trong ngân sách 480 lần gập và chỉ khi còn ≥ 0,8 giờ. Mọi thất bại được bắt và ghi vào HẠN CHẾ.
#        Lý do: nó KHÔNG ảnh hưởng mục tiêu chính J = reward − λ·KL, nhưng nếu chạy được thì là cột tự nhiên
#        tính mạnh nhất của bài này. Số mẫu ít hơn DRAKES nhiều -> chỉ dùng để so THỨ TỰ, ghi rõ trong paper.
#  ---- CHIA ACC ----
#   207 job (180 huấn luyện + 27 mốc/kiểm pipeline) chia cho 16 acc theo chi phí ước lượng: mỗi acc 12–14 job,
#   ƯỚC LƯỢNG 8,7–9,1 giờ trên 2 GPU (lệch giữa các acc < 0,5 giờ). Ước lượng dùng hệ số 1,3× bài DNA; hệ số
#   ĐO ĐƯỢC là 1,08× nên thời gian THẬT kỳ vọng ~7,6 giờ/acc. MAX_HOURS = 11.3 và RESUME vẫn bật.
#  ---- GỘP ----
#   Dùng gop_f1.py (cùng mã, chỉ đổi MAX_PRIO = 0 và SHARD = None): gắn results.jsonl của cả 16 acc làm
#   input rồi chạy — không chạy job nào, chỉ in mọi bảng + KIỂM PIPELINE + BẢNG THẮNG/THUA + KẾT LUẬN.
#  ---- Chẩn đoán lỗi (tất cả ghi vào log.txt) ----
#   môi trường lúc đầu; ▶ khi mỗi job bắt đầu; [nhịp] tiến độ + bộ nhớ mỗi HEARTBEAT_MIN phút; [TREO?] + ngăn xếp
#   nếu một job đứng yên > STALL_MIN phút; LỖI kèm bước/spec/bộ nhớ/dòng code; [NaN/Inf] bỏ bước cập nhật hỏng;
#   crash cứng (segfault/abort CUDA) qua faulthandler; cuối log: TÓM TẮT LỖI / CẢNH BÁO.
# =============================================================================
import os, sys, gc, math, time, json, copy, threading, traceback, queue, glob, zlib, pickle, types, struct, base64
import faulthandler, platform, shutil, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------- DÒNG LỆNH + MODULE CỦA REPO -----------------------------
#  MỘT file cố định cho mọi account; phần việc chọn bằng tham số dòng lệnh (xem README.md):
#     python finetune_selftm.py --shard k     account thứ k (k = 0 … NSHARD-1)
#     python finetune_selftm.py               một máy chạy hết (cần nhiều phiên; RESUME tự chạy tiếp)
#     python finetune_selftm.py --merge       chỉ nạp kết quả của mọi account rồi tổng hợp (không chạy job)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import dataloader_proteindpo as dl
from fmif.model import FMIF
from protein_oracle.oracle import FOracle
from dataloader_proteindpo import F_MODELS, _FCACHE, _f_sd


def _parse_cli():
    import argparse
    ap = argparse.ArgumentParser(description="SELF-TM trên bài protein của DRAKES (inverse folding) (xem README.md)",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--shard", type=int, default=None,
                    help="account thứ mấy (0 … NSHARD-1); bỏ trống = một máy chạy hết")
    ap.add_argument("--nshard", type=int, default=None, help="số account chia job (mặc định: NSHARD trong CONFIG)")
    ap.add_argument("--merge", action="store_true",
                    help="chỉ nạp kết quả của mọi account rồi tổng hợp, không chạy job (= SHARD None, MAX_PRIO 0)")
    ap.add_argument("--max-prio", type=int, default=None, help="chỉ chạy job có ưu tiên ≤ giá trị này")
    ap.add_argument("--quick", action="store_true", help="bản siêu nhỏ để kiểm code (số liệu vô nghĩa)")
    ap.add_argument("--data-dir", default=None, help="thư mục dữ liệu theo bố cục BASE_PATH của DRAKES "
                    "(mặc định: data_and_model/ ở gốc repo; trên Kaggle: /tmp/data_and_model)")
    ap.add_argument("--out", default=None, help="thư mục kết quả (mặc định: outputs/hupo_results_<VER>[_s<k>])")
    ap.add_argument("--results-dir", action="append", default=[],
                    help="thư mục chứa results*.jsonl đã có (đọc đệ quy, lặp lại được); --merge mặc định đọc outputs/")
    a, _ = ap.parse_known_args()        # bỏ qua tham số lạ (vd. '-f kernel.json' khi chạy trong notebook)
    if a.merge and a.shard is not None:
        ap.error("--merge không dùng cùng --shard")
    return a


_ARGS = _parse_cli()


# ------------------------------- CONFIG --------------------------------------
QUICK = False           # True = bản siêu nhỏ để kiểm tra code (số liệu vô nghĩa)
SEEDS = [0, 1, 2, 3, 4]
MAX_PRIO = 9            # chỉ chạy job có ưu tiên ≤ MAX_PRIO (1 = quan trọng nhất; danh sách job ở cuối CONFIG)
MAX_HOURS = 11.3        # không BẮT ĐẦU job mới nếu (đã chạy + ước lượng job) vượt mức này (Kaggle: 12 giờ)
RESUME = True           # bỏ qua job đã có kết quả (results*.jsonl trong thư mục kết quả hoặc /kaggle/input)
SHARD = None            # account thứ mấy: đặt bằng --shard k (None = một acc chạy hết, cần nhiều phiên)
NSHARD = 6
VER = "s2p"
ACCEPT_VERS = ("f1", "g1p", "s1p", "s1q", "c1", "s2p")   # dùng lại kết quả của các phiên bản này (job cùng tên)
HEARTBEAT_MIN = 15      # mỗi bao nhiêu phút ghi một dòng [nhịp] (job đang chạy, bước, bộ nhớ GPU/RAM/đĩa)
STALL_MIN = 30          # job không tiến quá bao nhiêu phút -> ghi [TREO?] + ngăn xếp lời gọi
DEBUG = False           # True CHỈ khi cần truy một lỗi CUDA/NaN lặp lại (phải Restart kernel trước)

# --- áp tham số dòng lệnh (thay cho việc sửa tay SHARD / MAX_PRIO trong từng bản sao của file) ---
QUICK = QUICK or _ARGS.quick
if _ARGS.nshard is not None:
    NSHARD = _ARGS.nshard
if _ARGS.max_prio is not None:
    MAX_PRIO = _ARGS.max_prio
if _ARGS.merge:
    SHARD, MAX_PRIO = None, 0          # như file GOP_*.py cũ: không job nào có ưu tiên ≤ 0 -> chỉ nạp kết quả + tổng hợp
elif _ARGS.shard is not None:
    if not 0 <= _ARGS.shard < NSHARD:
        sys.exit(f"--shard phải nằm trong 0 … {NSHARD - 1} (NSHARD = {NSHARD})")
    SHARD = _ARGS.shard
DATA_DIR = os.path.abspath(_ARGS.data_dir) if _ARGS.data_dir else dl.DEFAULT_DATA_DIR
RESULT_DIRS = [os.path.abspath(d) for d in _ARGS.results_dir] or ([os.path.join(HERE, "outputs")] if _ARGS.merge else [])

# --- huấn luyện chung (Y HỆT bài DNA p1/p2) ---
DEF_EPS = 0.2           # trộn phòng thủ q = (1−ε)π_θ̄ + ε π_old (trộn CẢ ĐƯỜNG, xem sample_q)
PPO_EPOCHS, PPO_CLIP = 4, 0.2

# --- F: DRAKES inverse folding (ProteinDPO; Wang et al. ICLR'25) ---
#  Link zip dữ liệu DRAKES (F_URL) và bố cục thư mục: dataloader_proteindpo.py. DATA_DIR đặt bằng --data-dir.
F_DIR = dl.work_dir(DATA_DIR)   # băng xương sống f_bank.pt đã dựng (không vào output)
F_ALPHA = "ACDEFGHIKLMNPQRSTVWYX"   # 21 chữ (X = chưa biết). MASK = 21 -> vocab của mô hình = 22
F_MASK, F_VOCAB = 21, 22
F_KNN = 30              # = num_edges của checkpoint (ProteinMPNN k_neighbors)
F_K, F_BLK = 80, 2      # đệm tới 80 (dài nhất thật 74; mã gốc max_len = 75); mở 2 vị trí/bước -> 40 bước/đường
F_NCTX, F_M = 4, 32     # 4 xương sống KHÁC NHAU × 32 chuỗi = 128 lần gọi reward/lô (bằng bài DNA)
F_LR = 1e-4             # như DRAKES fine-tune
F_STEPS, F_EVERY = 750, 94       # 750 lô × 128 = 96k lần gọi reward — Y HỆT ngân sách bài DNA
F_NSUB = 6              # số bước (trạng thái)/đường dùng huấn luyện mỗi epoch. Đặt sao cho TỈ LỆ bước được lấy
                        # mẫu bằng bài DNA: DNA 8/50 = 16%; ở đây 6/40 = 15% (và tỉ lệ VỊ TRÍ cũng 15% vs 16%)
F_EVAL_NPER, F_EVAL_B = 128, 96  # 128 chuỗi/protein test (ĐÚNG như DRAKES) -> 12×128 = 1536 chuỗi mỗi lần đánh giá
F_ORC_B = 96            # cỡ lô gọi oracle
F_LL_REPS = 8           # số mức che để ước lượng App-Log-Lik (ELBO any-order dưới π_old)
F_CHUNK = 96            # số trạng thái mỗi khúc forward/backward (giới hạn bộ nhớ; GNN tốn hơn CNN nhiều).
                        # Bộ mã hoá được tính lại mỗi khúc (chỉ trên F_NCTX protein khác nhau) nên khúc càng
                        # lớn càng rẻ; 96 trạng thái ≈ 2,1 GB đồ thị với fp16, ≈ 4,1 GB với fp32 -> vừa T4.
F_AMP = True            # fp16 trên GPU (oracle luôn fp32); tự kiểm lúc đầu, lệch/lỗi -> fp32
F_FM_STEPS, F_FM_MIN_T, F_FM_TEMP = 50, 1e-2, 0.1    # bộ lấy mẫu flow-matching CHÍNH THỨC (chỉ để kiểm pipeline)
F_CALL_MARKS = [24_000, 48_000, 72_000, 96_000]
F_KL_BUDGETS = [2, 5, 10, 15, 20, 25, 30, 40]
F_LAMS = (0.00625, 0.0125)
G1_FM = True          # danh gia LAN 2 bang sampler flow-matching cua DRAKES
TUNE_SEEDS, TEST_SEEDS = (0, 1), (2, 3, 4)   # chọn cấu hình CHỈ bằng TUNE_SEEDS; bảng cuối CHỈ trên TEST_SEEDS
F_PUB = {  # DRAKES ICLR'25 Bảng 2: (Pred-ddG median, %(ddG>0), seq-recovery, scRMSD median Å)
    "pretrained": (-0.544, 0.366, 0.440, 0.849),
    "DRAKES": (1.095, 0.864, float("nan"), 0.918),
    "DRAKES(α=0)": (1.108, 1.000, float("nan"), 7.307)}
PUB_TOL = (0.25, 0.10, 0.05)    # luật khớp pipeline: |Pred-ddG − công bố| ≤ max(25%·|công bố|, PUB_ABS);
PUB_ABS = 0.15                  #   |%(ddG>0) − công bố| ≤ 10 điểm %; |seq-rec − công bố| ≤ 5 điểm %
F_SCRMSD = True                 # giai đoạn PHỤ sau khi mọi job xong (xem f1-6); lỗi -> bỏ, không ảnh hưởng gì
F_SCRMSD_BUDGET = 480            # tổng số lần gập ESMFold cho acc này
F_SCRMSD_RESERVE = 0.8          # chỉ bắt đầu nếu còn ≥ bao nhiêu giờ trong MAX_HOURS
F_ESMFOLD = "facebook/esmfold_v1"   # bản thuần PyTorch trong transformers (KHÔNG cần openfold/biên dịch CUDA)
#  phút/job: thời gian THẬT đo ở D1/D2/D3 (T4, 1 job/GPU) × 1,3 (hệ số chi phí mạng của bài này, đo cục bộ).
#  Chỉ dùng để CHIA job cho các acc (chỉ tỉ lệ giữa các họ quan trọng) và để chặn MAX_HOURS.
EST_MIN = dict(self=205.0, ppo=86.0, wdce=68.0, ref=4.0, dtm=77.0, sdpo=110.0, dmpo=104.0)

#  LÕI thuật toán (phần ƯỚC LƯỢNG + 6 họ proj_*) được giữ NGUYÊN VĂN từ p1/p2 để số liệu hai bài so được với nhau;
#  nó gọi các tên D_* nên ở đây đặt BÍ DANH trỏ sang tham số của bài protein (không có tham số nào bị đổi nghĩa).
D_CHUNK, D_LR, D_M, D_NCTX = F_CHUNK, F_LR, F_M, F_NCTX
D_LAMS, D_KL_BUDGETS, D_CALL_MARKS, D_PUB = F_LAMS, F_KL_BUDGETS, F_CALL_MARKS, F_PUB
SAMP = []               # (λ, tên, seed) của các mẫu đã lưu -> giai đoạn scRMSD

if QUICK:
    F_BLK, F_M, F_NCTX = 8, 8, 2
    F_STEPS, F_EVERY = 4, 2
    F_NSUB, F_CHUNK = 4, 16
    F_EVAL_NPER, F_EVAL_B = 4, 48
    F_LL_REPS, F_FM_STEPS = 2, 8
    F_CALL_MARKS = [16, 32]
    F_SCRMSD_BUDGET = 12
    SEEDS, TEST_SEEDS = [0, 1, 2], (2,)
    D_CHUNK, D_M, D_NCTX = F_CHUNK, F_M, F_NCTX


# ------------------------------- DANH SÁCH JOB -------------------------------
#  JOBS: (phần, λ, tên, ưu tiên, spec, seeds).  kind: self | wdce | ppo | dtm | sdpo | dmpo | ref.
#  TÊN cấu hình giữ ĐÚNG như bài DNA -> cùng tên = CÙNG công thức, chỉ khác bài.
def _self(**kw):
    d = dict(kind="self", epochs=4, c="1", eps=DEF_EPS, wmode="exp", step=1.0)
    d.update(kw)
    return d


def _wdce(**kw):
    d = dict(kind="wdce", epochs=4, eps=DEF_EPS, buf=8)
    d.update(kw)
    return d


_F = dict(steps=F_STEPS, every=F_EVERY, temper=0.25, nctx=F_NCTX, M=F_M, n_sub=F_NSUB, lr=F_LR, mix="path")
_E2 = dict(buf=8, elbo=1.0, elbo_m=2)
_PPO = dict(kind="ppo", steps=4 * F_STEPS, every=4 * F_EVERY, epochs=PPO_EPOCHS, n_sub=F_NSUB, lr=F_LR,
            ppo_b=F_NCTX, ppo_m=F_M)                 # 750 lô × 128 = 96k lần gọi, 4 cập nhật/lô
_B3 = dict(steps=F_STEPS, every=F_EVERY, nctx=F_NCTX, M=F_M, lr=F_LR, buf=8, epochs=4)   # khung chung 3 họ mới


def _dtm(**kw):
    return dict(_B3, kind="dtm", cv=1.0, **kw)       # bản D3 (tham số `step`), xem ghi chú trong proj_dtm


def _sdpo(**kw):
    #  src='ref': x_0 ~ p_ref (như dữ liệu offline của mã gốc). rep=4 mức che/mẫu (mã gốc 1) — bản MẠNH HƠN.
    return dict(_B3, kind="sdpo", src="ref", rep=4, **kw)     # beta = L·λ -> đích = π* của ta


def _dmpo(**kw):
    return dict(_B3, kind="dmpo", rep=4, **dict(dict(cstr=1.0), **kw))   # alpha = λ (rep=4 như mã gốc)
F_SPEC = {
    "REF:pretrained": dict(kind="ref", model="if_pre", sampler="block"),
    "REF:DRAKES": dict(kind="ref", model="if_drakes", sampler="block"),
    "REF:DRAKES(α=0)": dict(kind="ref", model="if_drakes0", sampler="block"),
    "REF:pretrained@fm": dict(kind="ref", model="if_pre", sampler="fm"),
    "REF:DRAKES@fm": dict(kind="ref", model="if_drakes", sampler="fm"),
    "REF:DRAKES(α=0)@fm": dict(kind="ref", model="if_drakes0", sampler="fm"),
    "SELF+E-R.0625:T25:R8:E2x": _self(**_F, wmode="geo", step=0.0625, **_E2),
    "SELF+E-R.125:T25:R8:E2x": _self(**_F, wmode="geo", step=0.125, **_E2),
    "SELF+E-R.25:T25:R8:E2x": _self(**_F, wmode="geo", step=0.25, **_E2),
    "RKL-PPO:lr1e-5": dict(_PPO, lr=1e-5),
    "RKL-PPO:lr3e-5": dict(_PPO, lr=3e-5),
    "RKL-PPO": dict(_PPO),                              # lr 1e-4 (như DRAKES)
    "WDCE:T25:R8:lr1e-5": _wdce(**dict(_F, lr=1e-5)),
    "WDCE:T25:R8:lr3e-5": _wdce(**dict(_F, lr=3e-5)),
    "WDCE:T25:R8": _wdce(**_F),                         # lr 1e-4
    "DTM:s.125:R8": _dtm(step=0.125),       # 8 nấc tilt
    "DTM:s.25:R8": _dtm(step=0.25),         # 4 nấc
    "DTM:s.5:R8": _dtm(step=0.5),           # 2 nấc
    "SDPO:R8:lr3e-5": _sdpo(lr=3e-5),
    "SDPO:R8": _sdpo(),                     # lr 1e-4
    "SDPO:R8:lr3e-4": _sdpo(lr=3e-4),       # lưới DỊCH LÊN: loss của SDPO nhỏ hơn ~1000× (luật p1-6)
    "DMPO:R8:c0": _dmpo(cstr=0.0),          # không trừ baseline (= SNIS thuần)
    "DMPO:R8:c.5": _dmpo(cstr=0.5),
    "DMPO:R8:c1": _dmpo(cstr=1.0),          # centering_strength = 1 (mặc định của mã gốc)
    # ---- s2: 18 cau hinh LHS log-uniform tren 6 num (them temper, n_sub) ----
    'S2:a.0533:lr6.4e-5:b4:e.0606:t.5585:n5': _self(**dict(_F, lr=6.4e-05, temper=0.5585, n_sub=5), wmode="geo", step=0.0533, eps=0.0606, **dict(_E2, buf=4)),
    'S2:a.089:lr1.1e-4:b4:e.0443:t.6596:n2': _self(**dict(_F, lr=0.00011, temper=0.6596, n_sub=2), wmode="geo", step=0.089, eps=0.0443, **dict(_E2, buf=4)),
    'S2:a.2476:lr3.7e-5:b16:e.0969:t.1249:n8': _self(**dict(_F, lr=3.7e-05, temper=0.1249, n_sub=8), wmode="geo", step=0.2476, eps=0.0969, **dict(_E2, buf=16)),
    'S2:a.2179:lr2.2e-4:b16:e.3955:t.2058:n7': _self(**dict(_F, lr=0.00022, temper=0.2058, n_sub=7), wmode="geo", step=0.2179, eps=0.3955, **dict(_E2, buf=16)),
    'S2:a.2814:lr3.1e-5:b2:e.0324:t.1057:n5': _self(**dict(_F, lr=3.1e-05, temper=0.1057, n_sub=5), wmode="geo", step=0.2814, eps=0.0324, **dict(_E2, buf=2)),
    'S2:a.0469:lr2.7e-4:b32:e.0379:t.339:n3': _self(**dict(_F, lr=0.00027, temper=0.339, n_sub=3), wmode="geo", step=0.0469, eps=0.0379, **dict(_E2, buf=32)),
    'S2:a.0689:lr1.6e-4:b8:e.2893:t.0895:n11': _self(**dict(_F, lr=0.00016, temper=0.0895, n_sub=11), wmode="geo", step=0.0689, eps=0.2893, **dict(_E2, buf=8)),
    'S2:a.1687:lr3.8e-4:b2:e.2475:t.0543:n3': _self(**dict(_F, lr=0.00038, temper=0.0543, n_sub=3), wmode="geo", step=0.1687, eps=0.2475, **dict(_E2, buf=2)),
    'S2:a.1917:lr1.9e-4:b16:e.0709:t.287:n2': _self(**dict(_F, lr=0.00019, temper=0.287, n_sub=2), wmode="geo", step=0.1917, eps=0.0709, **dict(_E2, buf=16)),
    'S2:a.0783:lr5.3e-5:b16:e.0518:t.0642:n3': _self(**dict(_F, lr=5.3e-05, temper=0.0642, n_sub=3), wmode="geo", step=0.0783, eps=0.0518, **dict(_E2, buf=16)),
    'S2:a.1011:lr9.1e-5:b4:e.0829:t.1742:n4': _self(**dict(_F, lr=9.1e-05, temper=0.1742, n_sub=4), wmode="geo", step=0.1011, eps=0.0829, **dict(_E2, buf=4)),
    'S2:a.0413:lr2.2e-5:b8:e.1548:t.4004:n10': _self(**dict(_F, lr=2.2e-05, temper=0.4004, n_sub=10), wmode="geo", step=0.0413, eps=0.1548, **dict(_E2, buf=8)),
    'S2:a.1306:lr3.2e-4:b16:e.1133:t.9202:n8': _self(**dict(_F, lr=0.00032, temper=0.9202, n_sub=8), wmode="geo", step=0.1306, eps=0.1133, **dict(_E2, buf=16)),
    'S2:a.1484:lr7.6e-5:b4:e.1324:t.243:n6': _self(**dict(_F, lr=7.6e-05, temper=0.243, n_sub=6), wmode="geo", step=0.1484, eps=0.1324, **dict(_E2, buf=4)),
    'S2:a.1149:lr1.3e-4:b4:e.181:t.7791:n3': _self(**dict(_F, lr=0.00013, temper=0.7791, n_sub=3), wmode="geo", step=0.1149, eps=0.181, **dict(_E2, buf=4)),
    'S2:a.0363:lr4.5e-5:b32:e.4624:t.4729:n9': _self(**dict(_F, lr=4.5e-05, temper=0.4729, n_sub=9), wmode="geo", step=0.0363, eps=0.4624, **dict(_E2, buf=32)),
    'S2:a.032:lr2.6e-5:b8:e.3383:t.0758:n6': _self(**dict(_F, lr=2.6e-05, temper=0.0758, n_sub=6), wmode="geo", step=0.032, eps=0.3383, **dict(_E2, buf=8)),
    'S2:a.0606:lr4.6e-4:b8:e.2117:t.1475:n4': _self(**dict(_F, lr=0.00046, temper=0.1475, n_sub=4), wmode="geo", step=0.0606, eps=0.2117, **dict(_E2, buf=8)),
}
SPECS = dict(F=F_SPEC)
JOBS = []


def _add(part, lam, names, prio, seeds=None):
    for n in names:
        JOBS.append((part, lam, n, prio, SPECS[part][n], seeds))


_REF_B = ["REF:pretrained", "REF:DRAKES", "REF:DRAKES(α=0)"]
_REF_F = ["REF:pretrained@fm", "REF:DRAKES@fm", "REF:DRAKES(α=0)@fm"]
#  SÁU họ, 3 cấu hình/họ, lưới đặt ở VÙNG GIỮA của lưới p1/p2 (luật f1-3).
FAM = dict(SELF=("SELF+E-R.0625:T25:R8:E2x", "SELF+E-R.125:T25:R8:E2x", "SELF+E-R.25:T25:R8:E2x"),
           PPO=("RKL-PPO:lr1e-5", "RKL-PPO:lr3e-5", "RKL-PPO"),
           WDCE=("WDCE:T25:R8:lr1e-5", "WDCE:T25:R8:lr3e-5", "WDCE:T25:R8"),
           DTM=("DTM:s.125:R8", "DTM:s.25:R8", "DTM:s.5:R8"),
           SDPO=("SDPO:R8:lr3e-5", "SDPO:R8", "SDPO:R8:lr3e-4"),
           DMPO=("DMPO:R8:c0", "DMPO:R8:c.5", "DMPO:R8:c1"))
GRID = {l: tuple(n for ns in FAM.values() for n in ns) for l in F_LAMS}
FROZEN_D = "SELF+E-R.125:T25:R8:E2x"      # cấu hình SELF thắng ở bài DNA (p1) — báo cáo riêng, KHÔNG quyết định
REF_D = FROZEN_D
#  (moc REF da co trong g1p/c1 — khong chay lai de danh cho ngan sach quet)
S2_CFG = ['S2:a.0533:lr6.4e-5:b4:e.0606:t.5585:n5', 'S2:a.089:lr1.1e-4:b4:e.0443:t.6596:n2', 'S2:a.2476:lr3.7e-5:b16:e.0969:t.1249:n8', 'S2:a.2179:lr2.2e-4:b16:e.3955:t.2058:n7', 'S2:a.2814:lr3.1e-5:b2:e.0324:t.1057:n5', 'S2:a.0469:lr2.7e-4:b32:e.0379:t.339:n3', 'S2:a.0689:lr1.6e-4:b8:e.2893:t.0895:n11', 'S2:a.1687:lr3.8e-4:b2:e.2475:t.0543:n3', 'S2:a.1917:lr1.9e-4:b16:e.0709:t.287:n2', 'S2:a.0783:lr5.3e-5:b16:e.0518:t.0642:n3', 'S2:a.1011:lr9.1e-5:b4:e.0829:t.1742:n4', 'S2:a.0413:lr2.2e-5:b8:e.1548:t.4004:n10', 'S2:a.1306:lr3.2e-4:b16:e.1133:t.9202:n8', 'S2:a.1484:lr7.6e-5:b4:e.1324:t.243:n6', 'S2:a.1149:lr1.3e-4:b4:e.181:t.7791:n3', 'S2:a.0363:lr4.5e-5:b32:e.4624:t.4729:n9', 'S2:a.032:lr2.6e-5:b8:e.3383:t.0758:n6', 'S2:a.0606:lr4.6e-4:b8:e.2117:t.1475:n4']
GRID = {l: tuple(S2_CFG) for l in F_LAMS}
for _l in F_LAMS:
    _add("F", _l, list(S2_CFG), 1, seeds=[0])
if QUICK:
    _KF = {"REF:pretrained", "REF:pretrained@fm", "SELF+E-R.125:T25:R8:E2x", "DTM:s.5:R8", "SDPO:R8",
           "DMPO:R8:c1", "DMPO:R8:c0", "WDCE:T25:R8", "RKL-PPO"}
    JOBS = [j for j in JOBS if j[1] == F_LAMS[0] and j[2] in _KF]


def _cost(spec):
    return EST_MIN[spec["kind"]]


# ------------------------------- HẠ TẦNG -------------------------------------
_RUN = f"hupo_results_{VER}" + ("" if SHARD is None else f"_s{SHARD}")
OUT = os.path.abspath(_ARGS.out) if _ARGS.out else (
    f"/kaggle/working/{_RUN}" if os.path.isdir("/kaggle/working") else os.path.join(HERE, "outputs", _RUN))
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
if DEBUG:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"         # phải đặt trước khi CUDA khởi tạo
    torch.autograd.set_detect_anomaly(True)
DEVICES = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
PRINT_LOCK, SEED_LOCK, RES_LOCK, KL_LOCK = threading.Lock(), threading.Lock(), threading.Lock(), threading.Lock()
RESULTS, EST, T_START, KEYLOCKS = [], {}, [time.time()], {}
torch.backends.cudnn.benchmark = True


def log(*a):
    s = " ".join(str(x) for x in a)
    with PRINT_LOCK:
        print(s, flush=True)
        with open(os.path.join(OUT, "log.txt"), "a") as f:
            f.write(s + "\n")


# ------------------------------- CHẨN ĐOÁN LỖI -------------------------------
STATUS = {}                                  # id luồng -> job đang chạy: label, t0, step, steps, t_step
FAILS, WARNS, SKIPS = [], [], []             # cho TÓM TẮT LỖI cuối log
RUNSTAT = dict(total=0, ok=0)
_NAN_OK = ("eps0", "wstep", "gnorm", "gnorm_late", "hfrac", "cv", "cstr", "essB_late", "neg_all", "dtm_wmax")   # cột được phép NaN theo thiết kế (gnorm: mọi bước bị bỏ -> có đếm riêng)
_FH = open(os.path.join(OUT, "log.txt"), "a")
faulthandler.enable(file=_FH, all_threads=True)  # segfault / abort CUDA: ngăn xếp mọi luồng vẫn vào log.txt


def _warn(message, category, filename, lineno, file=None, line=None):
    log(f"[cảnh báo Python] {category.__name__}: {message} ({os.path.basename(filename)}:{lineno})")


def _thread_exc(a):
    log(f"LỖI không bắt được trong luồng {a.thread.name if a.thread else '?'}:\n"
        + "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))


warnings.showwarning = _warn
threading.excepthook = _thread_exc


def _mem(dev=None):
    """Bộ nhớ GPU (đang dùng / đỉnh từ lần đặt lại / trống), RAM, đĩa — không bao giờ ném lỗi."""
    out = []
    for d in ([dev] if dev is not None else DEVICES):
        try:
            if d.type == "cuda":
                fr, to = torch.cuda.mem_get_info(d)
                out.append(f"{d}: dùng {torch.cuda.memory_allocated(d) / 2 ** 30:.2f} GB, đỉnh "
                           f"{torch.cuda.max_memory_allocated(d) / 2 ** 30:.2f} GB, trống {fr / 2 ** 30:.1f}/{to / 2 ** 30:.1f} GB")
        except Exception as e:
            out.append(f"{d}: không đọc được bộ nhớ ({e})")
    try:
        mi = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in open("/proc/meminfo"))}
        out.append(f"RAM trống {mi['MemAvailable'] / 2 ** 20:.1f}/{mi['MemTotal'] / 2 ** 20:.1f} GB")
    except Exception:
        pass
    try:
        out.append(f"đĩa trống {shutil.disk_usage(OUT).free / 2 ** 30:.1f} GB")
    except Exception:
        pass
    return " | ".join(out)


def _progress(it, steps):
    """Gọi mỗi lô trong vòng huấn luyện: cho [nhịp] biết job ở đâu và phát hiện treo."""
    st = STATUS.get(threading.get_ident())
    if st is not None:
        st["step"], st["steps"], st["t_step"] = it, steps, time.time()


def _rng(t):
    t = t.detach().float()
    f = torch.isfinite(t)
    if not bool(f.any()):
        return f"toàn NaN/Inf ({t.numel()})"
    v = t[f]
    return f"[{v.min().item():.3g}, {v.max().item():.3g}] NaN/Inf {int((~f).sum())}/{t.numel()}"


def _nonfinite(bad, limit, where, **diag):
    """Loss/gradient NaN/Inf: bước cập nhật đã bị BỎ (tham số giữ nguyên). Ghi chẩn đoán 3 lần đầu; quá `limit` -> dừng job."""
    bad[0] += 1
    if bad[0] <= 3:
        st = STATUS.get(threading.get_ident(), {})
        log(f"  [NaN/Inf] {st.get('label', '?')} {where}: BỎ bước cập nhật (lần {bad[0]}) | "
            + " | ".join(f"{k} {_rng(v) if torch.is_tensor(v) else f'{v:.4g}'}" for k, v in diag.items()))
    if bad[0] > limit:
        raise FloatingPointError(f"{bad[0]} bước cập nhật có loss/gradient NaN/Inf (> {limit}) — dừng job; "
                                 f"xem các dòng [NaN/Inf] ở trên")


def _where(e):
    """Dòng code CỦA FILE NÀY sâu nhất trong traceback (bỏ khung của torch/numpy)."""
    fs = traceback.extract_tb(e.__traceback__)
    own = [f for f in fs if not any(s in f.filename for s in ("site-packages", "dist-packages", "/lib/python"))]
    f = (own or fs or [None])[-1]
    return f"{f.name}() dòng {f.lineno}: {(f.line or '').strip()[:140]}" if f else "?"


def _job_failed(label, kw, dev, e):
    """Ghi LỖI đủ để sửa: loại lỗi, vị trí, job đang ở bước nào, spec, bộ nhớ, gợi ý. Trả 'oom' | 'fatal' | 'other'."""
    st = STATUS.get(threading.get_ident(), {})
    msg = str(e)
    kind = ("oom" if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in msg
            else "fatal" if dev.type == "cuda" and any(s in msg for s in ("CUDA error", "CUBLAS_STATUS", "CUDNN_STATUS"))
            else "other")
    hint = dict(oom="hết bộ nhớ GPU: xem 'đỉnh' ở dòng [nhịp]/▶; giảm F_CHUNK hoặc F_EVAL_B.",
                fatal="lỗi CUDA nghiêm trọng: ngữ cảnh GPU này hỏng, worker NGỪNG nhận job (GPU khác chạy tiếp). Vị trí báo "
                      "có thể lệch vì CUDA chạy bất đồng bộ -> chạy lại với DEBUG = True (Restart kernel) để biết đúng dòng.",
                other="")[kind]
    at = f"ở lô {st['step']}/{st['steps']}" if "step" in st else "khi chuẩn bị (chưa vào vòng huấn luyện)"
    log(f"LỖI ở {label} ({dev}) sau {(time.time() - st.get('t0', time.time())) / 60:.1f} phút, {at}\n"
        f"  {type(e).__name__}: {msg[:500]}\n  tại {_where(e)}\n"
        f"  spec = {kw['spec']}\n  bộ nhớ: {_mem(dev)}" + (f"\n  GỢI Ý: {hint}" if hint else "")
        + f"\n{traceback.format_exc()}")
    FAILS.append((label, f"{type(e).__name__}: {(msg.strip().splitlines() or [''])[0][:200]}", _where(e)))
    return kind


def _check_rows(label, rows):
    """Cảnh báo nếu số đo đánh giá có NaN/Inf (job vẫn 'xong' nhưng số liệu hỏng)."""
    bad = {}
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and not math.isfinite(v) and k not in _NAN_OK:
                bad.setdefault(k, []).append(r.get("step"))
    if bad:
        m = f"{label}: NaN/Inf trong kết quả — " + "; ".join(f"{k} ở bước {v[:6]}" for k, v in bad.items())
        log("  CẢNH BÁO " + m)
        WARNS.append(m)
    nb = max([r.get("n_nonfinite", 0) for r in rows] or [0])
    if nb:
        WARNS.append(f"{label}: đã bỏ {nb} bước cập nhật NaN/Inf (xem dòng [NaN/Inf])")
    na, ns = max([r.get("amp_skips", 0) for r in rows] or [0]), max([r.get("n_updates", 0) for r in rows] or [0])
    if ns and na > 0.05 * ns:
        WARNS.append(f"{label}: fp16 tràn số ở {na}/{ns} bước cập nhật (> 5%) — cân nhắc F_AMP = False")


def _heartbeat(stop):
    """Mỗi HEARTBEAT_MIN phút: job đang chạy + bộ nhớ. Job đứng yên > STALL_MIN phút: ghi ngăn xếp (một lần/job).
       Nếu phiên Kaggle bị giết (hết RAM, hết giờ), dòng [nhịp] cuối cho biết đang ở đâu."""
    dumped = set()
    while not stop.wait(HEARTBEAT_MIN * 60):
        now, parts = time.time(), []
        for tid, st in list(STATUS.items()):
            where = f"lô {st['step']}/{st['steps']}" if "step" in st else "chuẩn bị/đánh giá"
            parts.append(f"{st['label']} {where} ({(now - st['t0']) / 60:.0f} phút)")
            idle = now - st.get("t_step", st["t0"])
            if idle > STALL_MIN * 60 and (tid, st["label"]) not in dumped:
                dumped.add((tid, st["label"]))
                fr = sys._current_frames().get(tid)
                fs = [f for f in traceback.extract_stack(fr) if not f.filename.endswith(
                    ("module.py", "_contextlib.py", "threading.py"))] if fr is not None else []
                log(f"[TREO?] {st['label']}: {idle / 60:.0f} phút không tiến ({where}). Đang ở:\n"
                    + ("".join(traceback.format_list(fs)) or "(không lấy được ngăn xếp)"))
                WARNS.append(f"{st['label']}: đứng yên {idle / 60:.0f} phút (xem [TREO?])")
        log(f"[nhịp {(now - T_START[0]) / 3600:.2f} giờ] " + (" || ".join(parts) or "không có job đang chạy")
            + " | " + _mem())


def _env_info():
    log(f"Python {platform.python_version()} | torch {torch.__version__} (CUDA {torch.version.cuda}) | numpy "
        f"{np.__version__} | DEBUG={DEBUG}")
    for d in DEVICES:
        if d.type == "cuda":
            p = torch.cuda.get_device_properties(d)
            log(f"  {d}: {p.name}, {p.total_memory / 2 ** 30:.1f} GB")
    ins = sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else []
    res = glob.glob("/kaggle/input/**/results*.jsonl", recursive=True)
    log(f"  /kaggle/input: {ins or 'trống (không cần input)'} | file kết quả cũ: {res or 'không có'}")
    try:
        os.makedirs(F_DIR, exist_ok=True)
        log(f"  {_mem()} | chỗ tải tạm {F_DIR}: trống {shutil.disk_usage(F_DIR).free / 2 ** 30:.1f} GB")
    except Exception:
        log(f"  {_mem()}")


def _final_report():
    nf = sum(1 for f in FAILS if f[0] != "CHƯƠNG TRÌNH")
    left = RUNSTAT["total"] - RUNSTAT["ok"] - nf - len(SKIPS)
    log("\n===== TÓM TẮT LỖI / CẢNH BÁO =====")
    log(f"Job: {RUNSTAT['ok']} xong, {nf} lỗi, {len(SKIPS)} bỏ qua vì hết giờ"
        + (f", {left} chưa chạy (GPU hỏng hoặc chương trình dừng giữa chừng)" if left > 0 else ""))
    for label, msg, where in FAILS:
        log(f"  LỖI {label}: {msg}\n       tại {where}")
    for w in WARNS:
        log(f"  CẢNH BÁO {w}")
    if SKIPS:
        log("  Bỏ qua (chạy tiếp ở phiên sau): " + "; ".join(SKIPS))
    if not (FAILS or WARNS or SKIPS or left > 0):
        log("  Không có lỗi hay cảnh báo nào.")


def seed_all(seed, dev):
    with SEED_LOCK:
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed % (2 ** 31))


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def keylock(key):
    with KL_LOCK:
        return KEYLOCKS.setdefault(key, threading.Lock())


def _fork(dev, seed):
    """Ngữ cảnh RNG cố định (đánh giá dùng cùng nhiễu cho mọi phương pháp)."""
    class _F:
        def __enter__(self):
            self.cm = torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else [])
            self.cm.__enter__()
            (torch.cuda.manual_seed if dev.type == "cuda" else torch.manual_seed)(seed)

        def __exit__(self, *a):
            return self.cm.__exit__(*a)
    return _F()


def cache_load(name):
    """Tìm file cache trong thư mục kết quả rồi trong /kaggle/input (lần chạy trước gắn làm Dataset)."""
    own = os.path.join(CACHE, name)
    for p in [own] + sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)):
        if os.path.exists(p):
            try:
                obj = torch.load(p, map_location="cpu", weights_only=False)
                if p != own:
                    torch.save(obj, own)            # chép vào output để lần sau vẫn có
                return obj
            except Exception:
                log(f"[cache] không nạp được {p}:\n" + traceback.format_exc())
    return None


def cache_save(name, obj):
    try:
        torch.save(obj, os.path.join(CACHE, name))
    except Exception:
        log(f"[cache] không lưu được {name}:\n" + traceback.format_exc())


class _Opt:
    """Adam + cắt chuẩn gradient (clip=None: chỉ đo chuẩn). zero() -> backward(loss) nhiều khúc (cộng dồn) -> step() trả
       chuẩn gradient (trước khi cắt). Mạng có cờ amp trên GPU -> fp16 + GradScaler.
       Chuẩn NaN/Inf: KHÔNG cập nhật. Với fp16, gradient tràn số khi loss HỮU HẠN là chuyện bình thường của GradScaler (bỏ
       bước, giảm hệ số) -> overflow = True, đếm vào n_overflow, KHÔNG tính là lỗi; loss NaN/Inf mới là lỗi."""

    def __init__(s, net, lr, clip=1.0):
        s.ps = [p for p in net.parameters() if p.requires_grad]
        s.opt, s.clip = torch.optim.Adam(s.ps, lr=lr), clip
        s.sc = torch.amp.GradScaler("cuda") if (getattr(net, "amp", False) and s.ps[0].is_cuda) else None
        s.loss_ok, s.overflow, s.n_overflow = True, False, 0

    def zero(s):
        s.opt.zero_grad()
        s.loss_ok = True

    def backward(s, loss):
        s.loss_ok = s.loss_ok and bool(torch.isfinite(loss.detach()))
        (s.sc.scale(loss) if s.sc is not None else loss).backward()

    def step(s):
        if s.sc is not None:
            s.sc.unscale_(s.opt)
        g = float(torch.nn.utils.clip_grad_norm_(s.ps, s.clip if s.clip else float("inf")))
        s.overflow = s.sc is not None and s.loss_ok and not math.isfinite(g)
        s.n_overflow += int(s.overflow)
        if s.sc is not None:
            s.sc.step(s.opt)                         # tự bỏ bước nếu gradient có Inf/NaN
            s.sc.update()
        elif math.isfinite(g):
            s.opt.step()
        if not math.isfinite(g):
            s.opt.zero_grad()
        return g


# ------------------------------- LÕI LẤY MẪU ----------------------------------
#  Mọi mạng: net(c, x) -> logits [B, K, A], MASK = A. net.blk (mặc định 1) = số vị trí mở mỗi bước (thứ tự đều).
def _blk(net):
    return getattr(net, "blk", 1)


def gumbel_argmax(lg):
    u = torch.rand_like(lg).clamp_(1e-10, 1 - 1e-10)
    return (lg - torch.log(-torch.log(u))).argmax(-1)


def pick_k(m, k=1):
    """Chọn ĐỀU k vị trí còn che mỗi hàng. Trả mask boolean [B,K]."""
    noise = torch.rand(m.shape, device=m.device).masked_fill(~m, -1.0)
    if k == 1:
        return F.one_hot(noise.argmax(1), m.shape[1]).bool() & m
    return torch.zeros_like(m).scatter_(1, noise.topk(k, 1).indices, True) & m


@torch.no_grad()
def rollout(net, c, record=False, chunk=16384):
    """Sinh chuỗi bằng mở khoá (thứ tự đều, blk vị trí/bước). record: trả trạng thái/vị trí/giá trị (cho PPO)."""
    B, K, A, k = c.shape[0], net.K, net.A, _blk(net)
    if not record and B > chunk:
        return torch.cat([rollout(net, c[s:s + chunk])[0] for s in range(0, B, chunk)]), None
    x = torch.full((B, K), A, device=c.device, dtype=torch.long)
    X, S, V = [], [], []
    for _ in range(K // k):
        sel = pick_k(x == A, k)
        v = gumbel_argmax(F.log_softmax(net(c, x), -1))
        if record:
            X.append(x.clone()); S.append(sel.clone()); V.append(v.clone())
        x = torch.where(sel, v, x)
    return x, ((X, S, V) if record else None)


@torch.no_grad()
def sample_kl(net, ref, c):
    """Mẫu từ net + KL_path(net‖ref) CHÍNH XÁC theo kỳ vọng: Σ_bước Σ_{vị trí mở} KL(net(·|s_t)‖ref(·|s_t))."""
    B, K, A, k = c.shape[0], net.K, net.A, _blk(net)
    x = torch.full((B, K), A, device=c.device, dtype=torch.long)
    kl = torch.zeros(B, device=c.device)
    for _ in range(K // k):
        lmu = F.log_softmax(net(c, x), -1)
        lmu_p = F.log_softmax(ref(c, x), -1)
        sel = pick_k(x == A, k)
        kl += ((lmu.exp() * (lmu - lmu_p)).sum(-1) * sel).sum(-1)
        x = torch.where(sel, gumbel_argmax(lmu), x)
    return x, kl


def elbo_nll(net, c, a):
    """−ELBO any-order của masked diffusion: (K/m)·Σ_{vị trí bị che} −log μ. (= −elbo_lp, cùng mặt nạ ngẫu nhiên)"""
    mp, mc = elbo_mask(a, net.K)
    return -elbo_lp(net, c, a, mp, mc)


def elbo_mask(a, K):
    """Mức che ngẫu nhiên của ELBO any-order: trả (mp = mặt nạ [B,K], mc = số vị trí bị che [B,1])."""
    B = a.shape[0]
    mc = torch.randint(1, K + 1, (B, 1), device=a.device)
    mp = torch.rand(B, K, device=a.device).argsort(1).argsort(1) < mc
    return mp, mc


def elbo_lp(net, c, a, mp, mc):
    """log p(a) ước lượng bằng ELBO any-order tại MỘT mặt nạ cho trước: (K/m)·Σ_{bị che} log μ."""
    lg = F.log_softmax(net(c, a.masked_fill(mp, net.A)), -1).gather(-1, a.unsqueeze(-1)).squeeze(-1)
    return (lg * mp).sum(1) * net.K / mc.squeeze(1)


class CountQ:
    """Bọc reward thật để ĐẾM số lần gọi (đơn vị so sánh)."""

    def __init__(s, f):
        s.f, s.calls = f, 0

    def __call__(s, c, a):
        s.calls += int(a.shape[0])
        return s.f(c, a)


# ------------------------------- ƯỚC LƯỢNG -----------------------------------
@torch.no_grad()
def sample_q(pi, pi_old, c, eps, keep=False, mix="pos"):
    """Quỹ đạo từ đề xuất q, mở k = blk vị trí/bước (thứ tự đều).
       mix='pos': q(v|s) = (1−ε)π_θ̄(v|s) + ε π_old(v|s) TỪNG vị trí (v26–v29).
       mix='path': q(τ) = (1−ε)π_θ̄(τ) + ε π_old(τ) — mỗi đường rút thành phần một lần; điều kiện từng bước của q là
       hỗn hợp hậu nghiệm (trọng số ∝ xác suất tiền tố) -> ρ_K = π_θ̄/q ≤ 1/(1−ε) với MỌI độ dài chuỗi.
       Trả a, lw = log π_old(τ) − log q(τ), lrK = log π_θ̄(τ) − log q(τ) và (keep) dict: X trạng thái [n,T,K],
       P vị trí [n,T,k], V giá trị [n,T,k], LT = log π_θ̄(·|s_t) tại các vị trí mở [n,T,k,A], LQ = log q(bước t) [n,T]."""
    n, K, A, k = c.shape[0], pi.K, pi.A, _blk(pi)
    ar = torch.arange(n, device=c.device).unsqueeze(1)
    x = torch.full((n, K), A, device=c.device, dtype=torch.long)
    lw = torch.zeros(n, device=c.device)
    lrK = torch.zeros(n, device=c.device)
    if mix == "path":
        z = (torch.rand(n, device=c.device) < eps).view(n, 1, 1)
        la = torch.full((n,), math.log(1 - eps) if eps < 1 else -float("inf"), device=c.device)
        lb = torch.full((n,), math.log(eps) if eps > 0 else -float("inf"), device=c.device)
    Xs, Ps, Vs, LT, LQ = [], [], [], [], []
    for _ in range(K // k):
        noise = torch.rand((n, K), device=c.device).masked_fill(x != A, -1.0)
        pos = noise.argmax(1, keepdim=True) if k == 1 else noise.topk(k, 1).indices          # [n,k]
        lo = F.log_softmax(pi_old(c, x), -1)[ar, pos]                                          # [n,k,A]
        lt = F.log_softmax(pi(c, x), -1)[ar, pos]
        if mix == "pos":
            lq = torch.logaddexp(math.log(1 - eps) + lt, math.log(eps) + lo) if eps > 0 else lt
            v = gumbel_argmax(lq)
            vv = v.unsqueeze(-1)
            lq_s = lq.gather(-1, vv).squeeze(-1).sum(1)
        else:
            v = gumbel_argmax(torch.where(z, lo, lt))
            vv = v.unsqueeze(-1)
        lt_s = lt.gather(-1, vv).squeeze(-1).sum(1)
        lo_s = lo.gather(-1, vv).squeeze(-1).sum(1)
        if mix == "path":
            if 0 < eps < 1:
                lq_s = torch.logaddexp(la + lt_s, lb + lo_s) - torch.logaddexp(la, lb)
                la, lb = la + lt_s, lb + lo_s
            else:
                lq_s = lt_s if eps <= 0 else lo_s
        lw += lo_s - lq_s
        lrK += lt_s - lq_s
        if keep:
            Xs.append(x.clone()); Ps.append(pos); Vs.append(v); LT.append(lt); LQ.append(lq_s)
        x[ar, pos] = v
    out = None
    if keep:
        out = dict(X=torch.stack(Xs, 1), P=torch.stack(Ps, 1), V=torch.stack(Vs, 1), LT=torch.stack(LT, 1),
                   LQ=torch.stack(LQ, 1))
    return x, lw, lrK, out


def _ess(w, M):
    return float((1.0 / (w.view(-1, M) ** 2).sum(1)).mean() / M)


def _beta(lam, temper, it, steps):
    """Tempering lịch cố định: β tăng tuyến tính 0 -> 1/λ trong (temper·steps) lô đầu; mỏ neo luôn là π_old gốc."""
    return (1.0 / lam) * (min(1.0, (it + 1) / max(1.0, temper * steps)) if temper else 1.0)


def _resample(cx, M, cB, lwt, n_per=None):
    """Lấy lại n_per (mặc định M) mẫu/ngữ cảnh (của lô hiện tại) ∝ softmax(lwt) trên CẢ bộ đệm cùng ngữ cảnh.
       Trả chỉ số + ESS/kích thước."""
    sel, eb = [], []
    for g in cx[::M].tolist():
        idx = (cB == g).nonzero(as_tuple=True)[0]
        w = torch.softmax(lwt[idx], 0)
        sel.append(idx[torch.multinomial(w, n_per or M, replacement=True)])
        eb.append(float(1.0 / (w ** 2).sum()) / idx.numel())
    return torch.cat(sel), float(np.mean(eb))


def proj_self(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, nctx=D_NCTX, M=D_M,
              epochs=4, c="1", eps=DEF_EPS, n_sub=None, clip=1.0, temper=None, lr=None, wmode="exp", step=1.0,
              buf=1, elbo=0.0, elbo_m=1, mix="pos", **kw):
    """SELF-TM(α). Đề xuất q = (1−ε)π_θ̄ + επ_old; w̄ ∝ ρ_K e^{α d}, d = β·Q + log π_old(τ) − log π_θ̄(τ) (exp: α=1).
       Nhãn ĐƯỜNG tại mỗi vị trí mở ở bước t: c·ρ̄_{t−1}·π_θ̄(·|s_t) + (w̄ − c·ρ̄_K)·e_{v}, ρ_t = Π_{s≤t} π_θ̄/q (c='0' tắt CV).
       n_sub: số bước ngẫu nhiên/đường mỗi epoch (×T/n_sub). buf = R > 1 (replay): giữ R lô gần nhất; mỗi lô tính lại w̄
       với β, α HIỆN TẠI (ρ̄, π_θ̄ giữ ảnh chụp lúc sinh -> vẫn không chệch); mỗi lô chuẩn hoá riêng, trọng số 1/R.
       elbo > 0 (SELF+E): cộng elbo × ELBO any-order trên M mẫu sạch/ngữ cảnh lấy lại ∝ ρ_K e^{α d} trên CẢ bộ đệm (như
       WDCE) — cùng đích p_α ∝ π_θ̄^{1−α}π_β^α; nhãn đường giữ J, số hạng ELBO mang độ phủ. elbo_m: lấy lại elbo_m·M
       mẫu/ngữ cảnh (giảm nhiễu số hạng ELBO, không tốn thêm lần gọi reward). mix: xem sample_q. Mạng có cờ amp (D):
       forward/backward theo khúc D_CHUNK trạng thái (cộng dồn gradient — cùng loss)."""
    pi = copy.deepcopy(pi_old if init is None else init)
    op = _Opt(pi, D_LR if lr is None else lr, clip)
    K, A, k = pi.K, pi.A, _blk(pi)
    T = K // k
    cc = 0.0 if str(c) == "0" else 1.0
    b_cur = 0.0
    al = 1.0 if wmode == "exp" else step
    if wmode not in ("exp", "geo"):
        raise ValueError(wmode)
    ess, essK, essB, negs, gn, bad = [], [], [], [], [], [0]
    BUF = []
    chunk = D_CHUNK if getattr(pi, "amp", None) is not None else None
    if cb:
        cb(0, pi)
    for it in range(steps):
        _progress(it, steps)
        cx = ctx_sampler(nctx).repeat_interleave(M)
        n = cx.shape[0]
        ar = torch.arange(n, device=cx.device)
        with torch.no_grad():
            a, lw, lrK, Tr = sample_q(pi, pi_old, cx, eps, keep=True, mix=mix)
            qv = Qfn(cx, a)
            b_cur = _beta(lam, temper, it, steps)
            LM = Tr["LT"]                                                                         # [n,T,k,A]
            cum = torch.cumsum(LM.gather(-1, Tr["V"].unsqueeze(-1)).squeeze(-1).sum(-1) - Tr["LQ"], 1)   # log ρ_t
            prev = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)                       # log ρ_{t−1}
            BUF.append(dict(cx=cx, a=a, X=Tr["X"], P=Tr["P"], V=Tr["V"], Mc=LM.exp(), qv=qv, lw=lw, lrK=lrK,
                            rp=torch.softmax(prev.view(-1, M, T), 1).reshape(n, T),          # ρ̄_{t−1} (theo từng t)
                            rK=torch.softmax(cum[:, -1].view(-1, M), 1).reshape(n)))         # ρ̄_K
            BUF = BUF[-max(1, buf):]
            coef = []
            for e in BUF:
                wb = torch.softmax((e["lrK"] + al * (b_cur * e["qv"] + e["lw"] - e["lrK"])).view(-1, M), 1).reshape(-1)
                coef.append((cc * e["rp"], (wb - cc * e["rK"]).unsqueeze(1).expand(n, T)))
            ec, (a_co, b_co) = BUF[-1], coef[-1]
            ess.append(_ess(wb, M)); essK.append(_ess(ec["rK"], M))
            pv = ec["Mc"].gather(-1, ec["V"].unsqueeze(-1)).squeeze(-1)                             # [n,T,k]
            negs.append(float((a_co.unsqueeze(-1) * pv + b_co.unsqueeze(-1) < 0).float().mean()))
            if elbo > 0:
                cB, aB = torch.cat([e["cx"] for e in BUF]), torch.cat([e["a"] for e in BUF])
                lwt = torch.cat([e["lrK"] + al * (b_cur * e["qv"] + e["lw"] - e["lrK"]) for e in BUF])
        R = len(BUF)
        ns = T if (n_sub is None or n_sub >= T) else n_sub
        ns_e = ns if R == 1 else max(1, ns // R)
        for ep in range(epochs):
            op.zero()
            parts = []
            for e, (ac, bc) in zip(BUF, coef):
                idx = torch.rand(n, T, device=cx.device).argsort(1)[:, :ns_e]
                r_ = ar.unsqueeze(1).expand(n, ns_e)
                parts.append((e["X"][r_, idx].reshape(n * ns_e, K), e["cx"].repeat_interleave(ns_e),
                              e["P"][r_, idx].reshape(n * ns_e, k), e["V"][r_, idx].reshape(n * ns_e, k),
                              e["Mc"][r_, idx].reshape(n * ns_e, k, A), ac[r_, idx].reshape(-1), bc[r_, idx].reshape(-1)))
            xs, cs, ps, vs, ms, aa, bb = (torch.cat(z) for z in zip(*parts))
            Nt = xs.shape[0]
            ch = chunk or Nt
            loss = 0.0
            for s0 in range(0, Nt, ch):
                sl = slice(s0, s0 + ch)
                lg = F.log_softmax(pi(cs[sl], xs[sl]), -1)
                lg = lg.gather(1, ps[sl].unsqueeze(-1).expand(-1, -1, A))                         # [b,k,A]
                lp = lg.gather(-1, vs[sl].unsqueeze(-1)).squeeze(-1)                              # [b,k]
                soft = (ms[sl] * lg).sum(-1) if cc else torch.zeros_like(lp)
                l_ = -(aa[sl].unsqueeze(1) * soft + bb[sl].unsqueeze(1) * lp).sum() * (T / ns_e) / (nctx * R)
                op.backward(l_)
                loss = loss + l_.detach()
            if elbo > 0:
                with torch.no_grad():
                    sel, eb_ = _resample(cx, M, cB, lwt, n_per=elbo_m * M)
                if ep == 0:
                    essB.append(eb_)
                ne = sel.shape[0]
                che = chunk or ne
                for s0 in range(0, ne, che):
                    se = sel[s0:s0 + che]
                    l_ = elbo * elbo_nll(pi, cB[se], aB[se]).sum() / ne
                    op.backward(l_)
                    loss = loss + l_.detach()
            g = op.step()
            if not math.isfinite(g) and not op.overflow:
                _nonfinite(bad, max(20, steps * epochs // 50), f"lô {it} epoch {ep}", loss=loss.detach(), gnorm=g,
                           beta=b_cur, Q=ec["qv"], lw=ec["lw"], lrK=ec["lrK"], w=wb, coef_a=a_co, coef_b=b_co,
                           log_pi=lg.detach())
            elif ep == 0 and math.isfinite(g):
                gn.append(g)
        if cb and (it + 1) % every == 0:
            cb(it + 1, pi, ess_recent=float(np.mean(ess[-every:])), essK_recent=float(np.mean(essK[-every:])),
               neg_recent=float(np.mean(negs[-every:])), gnorm=float(np.mean(gn[-every:] or [np.nan])), beta=b_cur)
    q5 = max(1, len(ess) // 5)
    stats.update(ESS_frac=float(np.mean(ess)), ESS_late=float(np.mean(ess[-q5:])), essK_all=float(np.mean(essK)),
                 neg_all=float(np.mean(negs)), gnorm_late=float(np.mean(gn[-q5:] or [np.nan])), beta_final=b_cur,
                 eps_final=eps, alpha_late=al, n_nonfinite=bad[0], amp_skips=op.n_overflow,
                 n_updates=steps * epochs)
    if essB:
        stats["essB_late"] = float(np.mean(essB[-q5:]))
    return pi


def proj_wdce(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, nctx=D_NCTX, M=D_M,
              epochs=4, eps=DEF_EPS, clip=1.0, temper=None, lr=None, buf=1, wmode="exp", step=1.0, mix="pos",
              **kw):
    """MDNS-WDCE (Zhu et al., NeurIPS'25): quỹ đạo từ q, trọng số đường CHÍNH XÁC, rồi QUÊN quỹ đạo: che lại mẫu sạch
       a (mức che ngẫu nhiên) và fit ELBO any-order trên a.
       Trọng số: log w = lrK + α·(β·Q + lw − lrK)  (α=1: đích π_β như MDNS; α<1: đích bước mirror p_α ∝ π_θ̄^{1−α}π_β^α,
       π_θ̄ = ảnh chụp lúc sinh lô — WDCE-R.x). Replay: giữ `buf` lô; tự chuẩn hoá theo ngữ cảnh trên CẢ bộ đệm; mỗi
       epoch lấy lại M mẫu/ngữ cảnh ∝ w̄."""
    pi = copy.deepcopy(pi_old if init is None else init)
    op = _Opt(pi, D_LR if lr is None else lr, clip)
    BUF = []
    ess, essB, gn, b_cur, bad = [], [], [], 0.0, [0]
    al = 1.0 if wmode == "exp" else step
    if wmode not in ("exp", "geo"):
        raise ValueError(wmode)
    if cb:
        cb(0, pi)
    for it in range(steps):
        _progress(it, steps)
        cx = ctx_sampler(nctx).repeat_interleave(M)
        with torch.no_grad():
            a, lw, lrK, _ = sample_q(pi, pi_old, cx, eps, mix=mix)
            qv = Qfn(cx, a)
            BUF.append((cx, a, qv, lw, lrK))
            BUF = BUF[-buf:]
            b_cur = _beta(lam, temper, it, steps)
            ess.append(_ess(torch.softmax((lrK + al * (b_cur * qv + lw - lrK)).view(-1, M), 1), M))
            cB, aB = torch.cat([b[0] for b in BUF]), torch.cat([b[1] for b in BUF])
            qB, lwB, lrB = (torch.cat([b[k] for b in BUF]) for k in (2, 3, 4))
            lwt = lrB + al * (b_cur * qB + lwB - lrB)
            picks, eb = [], []
            for g in cx[::M].tolist():
                idx = (cB == g).nonzero(as_tuple=True)[0]
                w = torch.softmax(lwt[idx], 0)
                picks.append((idx, w))
                eb.append(float(1.0 / (w ** 2).sum()) / idx.numel())
            essB.append(float(np.mean(eb)))
        for ep in range(epochs):
            sel = torch.cat([idx[torch.multinomial(w, M, replacement=True)] for idx, w in picks])
            op.zero()
            loss = elbo_nll(pi, cB[sel], aB[sel]).mean()
            op.backward(loss)
            g = op.step()
            if not math.isfinite(g) and not op.overflow:
                _nonfinite(bad, max(20, steps * epochs // 50), f"lô {it} epoch {ep}", loss=loss.detach(), gnorm=g,
                           beta=b_cur, Q=qv, lw=lw, lrK=lrK, logw=lwt)
            elif ep == 0 and math.isfinite(g):
                gn.append(g)
        if cb and (it + 1) % every == 0:
            cb(it + 1, pi, ess_recent=float(np.mean(ess[-every:])), essB_recent=float(np.mean(essB[-every:])),
               gnorm=float(np.mean(gn[-every:] or [np.nan])), beta=b_cur)
    q5 = max(1, len(ess) // 5)
    stats.update(ESS_frac=float(np.mean(ess)), ESS_late=float(np.mean(ess[-q5:])), essB_late=float(np.mean(essB[-q5:])),
                 gnorm_late=float(np.mean(gn[-q5:] or [np.nan])), beta_final=b_cur, alpha_late=al,
                 n_nonfinite=bad[0], amp_skips=op.n_overflow, n_updates=steps * epochs)
    return pi


def proj_ppo(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, epochs=PPO_EPOCHS,
             n_sub=None, lr=None, ppo_b=1, ppo_m=D_M, **kw):
    """RL-D² RKL: PPO trên MDP mở khoá; advantage = Q − TB nhóm (ppo_b nhóm × ppo_m mẫu) gán cho mọi bước,
       cắt tỉ số 0.2, loss = pg + λ·KL(π_θ‖π_old) từng trạng thái. 1 'bước' = 1 cập nhật gradient (epochs/lô).
       n_sub: tập con n_sub trạng thái/đường, cố định trong lô. Forward/backward theo khúc D_CHUNK (mạng có cờ amp)."""
    EP = epochs
    pi = copy.deepcopy(pi_old if init is None else init)
    op = _Opt(pi, D_LR if lr is None else lr, clip=None)
    chunk = D_CHUNK if getattr(pi, "amp", None) is not None else None
    n_lo, gn, bad = max(1, steps // EP), [], [0]
    if cb:
        cb(0, pi)
    for o in range(n_lo):
        _progress(o, n_lo)
        c = ctx_sampler(ppo_b).repeat_interleave(ppo_m)
        with torch.no_grad():
            a, (X, S, V) = rollout(pi, c, record=True)
            q = Qfn(c, a).view(ppo_b, ppo_m)
            adv = (q - q.mean(1, keepdim=True)).view(-1)
            Xf, Sf, Vf = torch.cat(X), torch.cat(S), torch.cat(V)
            cf, advf = c.repeat(len(X)), adv.repeat(len(X))
            if n_sub is not None and n_sub < len(X):
                Bn = c.shape[0]
                tt = torch.rand(len(X), Bn, device=c.device).argsort(0)[:n_sub]
                flat = (tt * Bn + torch.arange(Bn, device=c.device)).reshape(-1)
                Xf, Sf, Vf, cf, advf = Xf[flat], Sf[flat], Vf[flat], cf[flat], advf[flat]
            Nt = Xf.shape[0]
            ch = chunk or Nt
            lmu_o, lp_b = [], []
            for s0 in range(0, Nt, ch):
                sl = slice(s0, s0 + ch)
                lmu_o.append(F.log_softmax(pi_old(cf[sl], Xf[sl]), -1))
                lp_b.append((F.log_softmax(pi(cf[sl], Xf[sl]), -1).gather(-1, Vf[sl].unsqueeze(-1)).squeeze(-1)
                             * Sf[sl]).sum(-1))
            lmu_o, lp_b = torch.cat(lmu_o), torch.cat(lp_b)
        for e_ in range(EP):
            op.zero()
            loss = 0.0
            for s0 in range(0, Nt, ch):
                sl = slice(s0, s0 + ch)
                lmu = F.log_softmax(pi(cf[sl], Xf[sl]), -1)
                lp = (lmu.gather(-1, Vf[sl].unsqueeze(-1)).squeeze(-1) * Sf[sl]).sum(-1)
                r = torch.exp(lp - lp_b[sl])
                pg = -torch.min(r * advf[sl], r.clamp(1 - PPO_CLIP, 1 + PPO_CLIP) * advf[sl]).sum() / Nt
                kl = ((lmu.exp() * (lmu - lmu_o[sl])).sum(-1) * Sf[sl]).sum(-1).sum() / Nt
                l_ = pg + lam * kl
                op.backward(l_)
                loss = loss + l_.detach()
            g = op.step()
            if not math.isfinite(g) and not op.overflow:
                _nonfinite(bad, max(20, n_lo * EP // 50), f"lô {o} epoch {e_}", loss=loss, gnorm=g, Q=q, adv=advf,
                           ratio=r.detach(), log_pi=lp.detach())
            elif e_ == 0 and math.isfinite(g):
                gn.append(g)
        done = (o + 1) * EP
        if cb and done % every < EP:
            cb(done, pi)
    stats.update(n_nonfinite=bad[0], amp_skips=op.n_overflow, n_updates=n_lo * EP,
                 gnorm_late=float(np.mean(gn[-max(1, len(gn) // 5):] or [np.nan])))
    return pi


# ---- (P1) BA BASELINE ĐỐI THỦ GẦN NHẤT — cài theo mã nguồn chính thức của từng paper -------------------------------
#  Mọi chi tiết KHÁC mã gốc đều được ghi ở đây (vì bài/thang reward khác) — paper sẽ ghi lại đúng danh sách này.
@torch.no_grad()
def sample_anchor(net, c):
    """Quỹ đạo từ net (mở k = blk vị trí/bước, thứ tự đều) + log π(·|s_t) tại CÁC VỊ TRÍ SẮP MỞ. Dùng cho DTM:
       trạng thái x_t trên đường đi chính là 'interpolant' của bài báo (các vị trí còn che của khối đang mở)."""
    n, K, A, k = c.shape[0], net.K, net.A, _blk(net)
    ar = torch.arange(n, device=c.device).unsqueeze(1)
    x = torch.full((n, K), A, device=c.device, dtype=torch.long)
    Xs, Ps, Vs, LT = [], [], [], []
    for _ in range(K // k):
        noise = torch.rand((n, K), device=c.device).masked_fill(x != A, -1.0)
        pos = noise.argmax(1, keepdim=True) if k == 1 else noise.topk(k, 1).indices
        lt = F.log_softmax(net(c, x), -1)[ar, pos]
        v = gumbel_argmax(lt)
        Xs.append(x.clone()); Ps.append(pos); Vs.append(v); LT.append(lt)
        x[ar, pos] = v
    return x, dict(X=torch.stack(Xs, 1), P=torch.stack(Ps, 1), V=torch.stack(Vs, 1), LT=torch.stack(LT, 1))

#  [f1] proj_dtm DƯỚI ĐÂY LÀ BẢN CỦA ĐỢT D3, DÙNG NGUYÊN VẸN (giống p2).
#  Bản của p1 (tham số hoá tương đối theo λ + tự chuẩn hoá trọng số về trung bình 1 trên cả bộ đệm)
#  PHÂN KỲ trên bài DNA: J_low âm ở cả 3 λ, chuẩn gradient tới 7.4e4, 10/60 job chết vì
#  FloatingPointError. Bản D3 chạy ổn định (20/20 job mỗi λ, J_low +4.17/+2.98/+1.51) nên bài protein
#  dùng bản D3 ngay từ đầu — đây là sửa lỗi cài đặt, KHÔNG phải làm yếu baseline.
def proj_dtm(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, nctx=D_NCTX, M=D_M,
             epochs=4, cv=1.0, n_sub=None, clip=1.0, lr=None, buf=1, step=0.25, **kw):
    """DTM — Discrete Tilt Matching (Chen, Wang, Potaptchik, Kim, Albergo; ICML'26): ĐỐI THỦ GẦN NHẤT của SELF-TM.
       Ủ tilt theo NẤC: a = 0 -> A = 1/λ qua nph = round(1/step) nấc, mỗi nấc cộng h = A/nph. Mỗi nấc:
         • ĐÓNG BĂNG π_a = mô hình ở đầu nấc; lấy mẫu TỪ π_a (không trộn ε, không neo về π_pre);
         • trọng số Esscher w = e^{h·Q(x_1)} (tỉ số Radon–Nikodym của nấc tilt);
         • nhãn có control variate c (bài báo dùng c = 1):
             T_c(v|x_t,i,x_1) = [c·π_a(v|x_t,i) + (w − c)·1{v = x_1^i}] / w
           -> loss = −Σ_{vị trí sắp mở} [ c·Σ_v π_a(v|x_t,i)·log π_θ(v|x_t,i) + (w − c)·log π_θ(x_1^i|x_t,i) ].
       KHÁC SELF-TM ở 3 điểm (đây chính là phần ta thêm): (1) mỏ neo là π_a của NẤC, không phải π_pre -> sai số fit mỗi
       nấc CỘNG DỒN (bài báo tự nêu: nấc nhỏ thì tích luỹ sai số, nấc lớn thì sập mode); (2) không có tỉ số đường
       π_pre/π_θ̄ nên không phải bước mirror (điểm bất động phụ thuộc đường đi); (3) không có đề xuất phòng thủ ε.
       GHI CHÚ CÀI ĐẶT (ghi rõ trong paper): bài báo dùng w THÔ. Ở đây Q ∈ [0, ~8] và h·Q tới ~20 nên e^{h·Q} tràn fp16;
       ta dùng w̃ = M·softmax(h·Q) trong nhóm M (TB = 1). Đây đúng là hằng số chuẩn hoá Z = E_a[e^{hr}] trong Prop 3.4
       của bài báo, chỉ đổi hệ số gradient của lô (không đổi điểm cực tiểu), và làm c = 1 trở thành control variate đúng
       nghĩa (cùng TB với trọng số). buf = số lô replay TRONG MỘT NẤC (cùng π_a, nên vẫn hợp lệ)."""
    pi = copy.deepcopy(pi_old if init is None else init)
    op = _Opt(pi, D_LR if lr is None else lr, clip)
    K, A, k = pi.K, pi.A, _blk(pi)
    T = K // k
    nph = max(1, int(round(1.0 / step)))
    h = (1.0 / lam) / nph
    bounds = [int(round(steps * (i + 1) / nph)) for i in range(nph)]
    chunk = D_CHUNK if getattr(pi, "amp", None) is not None else None
    ess, negs, gn, bad = [], [], [], [0]
    anchor, BUF, ph = None, [], -1
    if cb:
        cb(0, pi)
    for it in range(steps):
        _progress(it, steps)
        p_now = next((i for i, b in enumerate(bounds) if it < b), nph - 1)
        if p_now != ph:                                   # sang nấc mới: đóng băng π_a, xoá bộ đệm
            ph = p_now
            anchor = copy.deepcopy(pi).eval()
            anchor.requires_grad_(False)
            BUF = []
        cx = ctx_sampler(nctx).repeat_interleave(M)
        n = cx.shape[0]
        ar = torch.arange(n, device=cx.device)
        with torch.no_grad():
            a, Tr = sample_anchor(anchor, cx)
            qv = Qfn(cx, a)
            BUF.append(dict(cx=cx, X=Tr["X"], P=Tr["P"], V=Tr["V"], Mc=Tr["LT"].exp(), qv=qv))
            BUF = BUF[-max(1, buf):]
            coef = []
            for e in BUF:
                w = torch.softmax(h * e["qv"].view(-1, M), 1).reshape(-1) * M       # w̃, TB 1 trong nhóm
                coef.append((w - cv).unsqueeze(1).expand(e["X"].shape[0], T))
            ess.append(_ess(torch.softmax(h * qv.view(-1, M), 1), M))
            ec, b_co = BUF[-1], coef[-1]
            pv = ec["Mc"].gather(-1, ec["V"].unsqueeze(-1)).squeeze(-1)
            negs.append(float((cv * pv + b_co.unsqueeze(-1) < 0).float().mean()))
        R = len(BUF)
        ns = T if (n_sub is None or n_sub >= T) else n_sub
        ns_e = ns if R == 1 else max(1, ns // R)
        for ep in range(epochs):
            op.zero()
            parts = []
            for e, bc in zip(BUF, coef):
                idx = torch.rand(n, T, device=cx.device).argsort(1)[:, :ns_e]
                r_ = ar.unsqueeze(1).expand(n, ns_e)
                parts.append((e["X"][r_, idx].reshape(n * ns_e, K), e["cx"].repeat_interleave(ns_e),
                              e["P"][r_, idx].reshape(n * ns_e, k), e["V"][r_, idx].reshape(n * ns_e, k),
                              e["Mc"][r_, idx].reshape(n * ns_e, k, A), bc[r_, idx].reshape(-1)))
            xs, cs, ps, vs, ms, bb = (torch.cat(z) for z in zip(*parts))
            Nt = xs.shape[0]
            ch = chunk or Nt
            loss = 0.0
            for s0 in range(0, Nt, ch):
                sl = slice(s0, s0 + ch)
                lg = F.log_softmax(pi(cs[sl], xs[sl]), -1)
                lg = lg.gather(1, ps[sl].unsqueeze(-1).expand(-1, -1, A))
                lp = lg.gather(-1, vs[sl].unsqueeze(-1)).squeeze(-1)
                soft = (ms[sl] * lg).sum(-1) if cv else torch.zeros_like(lp)
                l_ = -(cv * soft + bb[sl].unsqueeze(1) * lp).sum() * (T / ns_e) / (nctx * R)
                op.backward(l_)
                loss = loss + l_.detach()
            g = op.step()
            if not math.isfinite(g) and not op.overflow:
                _nonfinite(bad, max(20, steps * epochs // 50), f"lô {it} nấc {ph} epoch {ep}", loss=loss.detach(),
                           gnorm=g, h=h, Q=ec["qv"], coef_b=b_co, log_pi=lg.detach())
            elif ep == 0 and math.isfinite(g):
                gn.append(g)
        if cb and (it + 1) % every == 0:
            cb(it + 1, pi, ess_recent=float(np.mean(ess[-every:])), neg_recent=float(np.mean(negs[-every:])),
               gnorm=float(np.mean(gn[-every:] or [np.nan])), beta=(ph + 1) * h)
    q5 = max(1, len(ess) // 5)
    stats.update(ESS_frac=float(np.mean(ess)), ESS_late=float(np.mean(ess[-q5:])), neg_all=float(np.mean(negs)),
                 gnorm_late=float(np.mean(gn[-q5:] or [np.nan])), beta_final=(ph + 1) * h, alpha_late=step,
                 n_nonfinite=bad[0], amp_skips=op.n_overflow, n_updates=steps * epochs, nphase=nph, dtm_h=h,
                 st_upd=ns * M * nctx)
    return pi


def proj_sdpo(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, nctx=D_NCTX, M=D_M,
              epochs=4, clip=1.0, lr=None, buf=1, beta=None, btok=None, src="ref", rep=1, **kw):
    """SDPO — Discrete Diffusion Trajectory Alignment via Stepwise Decomposition (Han, Wang, Xu, Chu, Dang, Ye, Chen,
       Yue, Ermon; mã: github.com/hanjq17/discrete-diffusion-sdpo, SDPO_dna/sdpo_gosai.py::training_step).
       Mỗi bước: chọn t ngẫu nhiên, che x_0 theo q(x_t|x_0), tính 'reward ẩn' g_θ = β·(log p̂_θ − log p̂_ref)/L rồi
       loss = KL( softmax(r) ‖ softmax(g_θ) ) trên nhóm N mẫu cùng ngữ cảnh. Điểm cực tiểu: p_θ ∝ p_ref·e^{r/β}.
       KHÁC mã gốc (ghi rõ trong paper): (1) β của mã gốc tính TRÊN MỖI TOKEN (chia L = số vị trí: xem
       _compute_loss_t -> token_nll = batch_nll/count), nên điểm cực tiểu là p_θ ∝ p_ref·e^{L·r/β}. Để đích ĐÚNG BẰNG
       π* ∝ π_pre·e^{r/λ} của ta thì β = L·λ. (Ghi chú cho paper: β = 0.5 mặc định của mã gốc ứng với λ hiệu dụng
       = β/L = 0.0025 — tilt cực mạnh, gần như chỉ tối đa reward; điều này khớp việc SDPO báo Pred-Activity 6.30 cao
       hơn DRAKES 5.61. Vì vậy so ở CÙNG λ là bắt buộc, không thể so với số đã công bố.)
       (2) Mã gốc huấn luyện OFFLINE trên ~700k chuỗi Gosai CÓ nhãn thật (x_0 ~ p_ref) + 2 vòng gán nhãn lại 10k mẫu.
       Ở đây KHÔNG ai được dùng 700k nhãn thật (ngân sách reward hộp đen 96k như mọi phương pháp), nên src='ref':
       mỗi bước lấy 128 mẫu MỚI từ p_ref rồi gán nhãn — đúng tinh thần 'dữ liệu offline rút từ p_ref' của mã gốc.
       src='cur' = biến thể 'Full Iter' (mẫu từ mô hình hiện tại). Kiểm bằng liệt kê chính xác (test_targets.py):
       src='ref' tới ĐÚNG π*, src='cur' KHÔNG (nhóm mẫu co về vùng reward cao nên chỉ ràng buộc được Δlog p tương đối
       trong vùng đó) -> chọn src='ref' làm mặc định, tức bản MẠNH HƠN cho baseline.
       (3) log p̂ ước lượng bằng ELBO any-order (một mặt nạ/mẫu, DÙNG CHUNG mặt nạ cho θ và ref) thay cho ELBO một
       mức t của MDLM: cùng là ước lượng không chệch của ELBO, và khớp hạ tầng đo của ta."""
    pi = copy.deepcopy(pi_old if init is None else init)
    op = _Opt(pi, D_LR if lr is None else lr, clip)
    K = pi.K
    be = (K * lam if btok is None else btok) if beta is None else K * beta   # β trên mỗi token (mã gốc)
    BUF, ess, gn, bad = [], [], [], [0]
    if cb:
        cb(0, pi)
    for it in range(steps):
        _progress(it, steps)
        cx = ctx_sampler(nctx).repeat_interleave(M)
        with torch.no_grad():
            a, _ = rollout(pi_old if src == "ref" else pi, cx)      # src='ref': x_0 ~ p_ref (như dữ liệu offline)
            qv = Qfn(cx, a)
            BUF.append((cx, a, qv))
            BUF = BUF[-max(1, buf):]
            ess.append(_ess(torch.softmax(qv.view(-1, M), 1), M))
        for ep in range(epochs):
            cs, xs, qs = BUF[int(torch.randint(0, len(BUF), (1,)).item())]
            op.zero()
            lp_t = 0.0
            lp_r = 0.0
            for _ in range(rep):                      # rep = 1: y như mã gốc (một mức che/mẫu)
                mp, mc = elbo_mask(xs, K)
                lp_t = lp_t + elbo_lp(pi, cs, xs, mp, mc) / rep
                with torch.no_grad():
                    lp_r = lp_r + elbo_lp(pi_old, cs, xs, mp, mc) / rep
            g_th = be * (lp_t - lp_r) / K          # = λ·Δlog p khi β = L·λ -> cực tiểu: p_θ ∝ p_ref·e^{r/λ}
            tgt = torch.softmax(qs.view(-1, M), 1)
            lsm = torch.log(tgt.clamp_min(1e-30)) - torch.log_softmax(g_th.view(-1, M), 1)
            loss = (tgt * lsm).sum(1).mean()
            op.backward(loss)
            g = op.step()
            if not math.isfinite(g) and not op.overflow:
                _nonfinite(bad, max(20, steps * epochs // 50), f"lô {it} epoch {ep}", loss=loss.detach(), gnorm=g,
                           Q=qs, g_th=g_th.detach(), beta=be)
            elif ep == 0 and math.isfinite(g):
                gn.append(g)
        if cb and (it + 1) % every == 0:
            cb(it + 1, pi, ess_recent=float(np.mean(ess[-every:])), gnorm=float(np.mean(gn[-every:] or [np.nan])),
               beta=be)
    q5 = max(1, len(ess) // 5)
    stats.update(ESS_frac=float(np.mean(ess)), ESS_late=float(np.mean(ess[-q5:])), gnorm_late=float(np.mean(gn[-q5:] or [np.nan])),
                 beta_final=be, sdpo_beta_tok=be, sdpo_src=(0.0 if src == "ref" else 1.0), n_nonfinite=bad[0],
                 amp_skips=op.n_overflow, n_updates=steps * epochs)
    return pi


def proj_dmpo(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, nctx=D_NCTX, M=D_M,
              epochs=4, clip=1.0, lr=None, buf=1, alpha=None, rep=2, cstr=1.0, **kw):
    """DMPO — Distribution Matching Policy Optimization (Zhu, Guo, Choi, Molodyk, Yuan, Tao, Chen; ICML'26 Spotlight;
       mã: github.com/yuchen-zhu-zyc/DMPO, DMPO/dmpo_trainer.py). WDCE: log ℓ = r/α + log(p_ref/p_v), trọng số
       w = softmax(ℓ) theo nhóm, TRỪ BASELINE w_real = w − softmax(−r/α + log(p_ref/p_v)) (advantage_centering_neg =
       true, centering_strength = 1 trong dmpo_train_config.yaml) rồi CE có trọng số (CÓ THỂ ÂM) trên vị trí bị che.
       log p ước lượng bằng ELBO (compute_ref_log_prob_elbo = true), rep mặt nạ, DÙNG CHUNG mặt nạ cho p_ref và p_v.
       KHÁC mã gốc (ghi rõ trong paper): (1) α = λ để đích ĐÚNG BẰNG π* của ta (mã gốc α=0.04 cho dLLM).
       (2) p_v làm mới MỖI lô (mã gốc mỗi F lô) để số lần gọi reward khớp; replay giữ `buf` lô như WDCE của ta.
       (3) rep = 2 mặt nạ (mã gốc 4) cho vừa ngân sách; coeff = 1 (không dùng ada_coeff)."""
    pi = copy.deepcopy(pi_old if init is None else init)
    op = _Opt(pi, D_LR if lr is None else lr, clip)
    K, A = pi.K, pi.A
    al = lam if alpha is None else alpha
    BUF, ess, negf, gn, bad = [], [], [], [], [0]
    if cb:
        cb(0, pi)
    for it in range(steps):
        _progress(it, steps)
        cx = ctx_sampler(nctx).repeat_interleave(M)
        n = cx.shape[0]
        with torch.no_grad():
            a, _ = rollout(pi, cx)                                  # p_v = ảnh chụp mô hình hiện tại
            qv = Qfn(cx, a)
            lp_pre = torch.zeros(n, device=cx.device)
            lp_cur = torch.zeros(n, device=cx.device)
            for _ in range(rep):
                mp, mc = elbo_mask(a, K)
                lp_pre += elbo_lp(pi_old, cx, a, mp, mc) / rep
                lp_cur += elbo_lp(pi, cx, a, mp, mc) / rep
            lrnd = lp_pre - lp_cur
            wp = torch.softmax((lrnd + qv / al).view(-1, M), 1).reshape(-1)
            wn = torch.softmax((lrnd - qv / al).view(-1, M), 1).reshape(-1)
            wreal = wp - cstr * wn
            BUF.append((cx, a, wreal))
            BUF = BUF[-max(1, buf):]
            ess.append(_ess(wp.view(-1, M), M))
            negf.append(float((wreal < 0).float().mean()))
        for ep in range(epochs):
            cs, xs, ws = BUF[int(torch.randint(0, len(BUF), (1,)).item())]
            op.zero()
            loss = 0.0
            for _ in range(rep):
                mp, mc = elbo_mask(xs, K)
                lg = F.log_softmax(pi(cs, xs.masked_fill(mp, A)), -1).gather(-1, xs.unsqueeze(-1)).squeeze(-1)
                ce = -(lg * mp).sum(1) / mp.sum(1).clamp(min=1)
                l_ = (ws * ce).sum() / rep
                op.backward(l_)
                loss = loss + l_.detach()
            g = op.step()
            if not math.isfinite(g) and not op.overflow:
                _nonfinite(bad, max(20, steps * epochs // 50), f"lô {it} epoch {ep}", loss=loss, gnorm=g, Q=qv,
                           logrnd=lrnd, w=wreal)
            elif ep == 0 and math.isfinite(g):
                gn.append(g)
        if cb and (it + 1) % every == 0:
            cb(it + 1, pi, ess_recent=float(np.mean(ess[-every:])), neg_recent=float(np.mean(negf[-every:])),
               gnorm=float(np.mean(gn[-every:] or [np.nan])), beta=1.0 / al)
    q5 = max(1, len(ess) // 5)
    stats.update(ESS_frac=float(np.mean(ess)), ESS_late=float(np.mean(ess[-q5:])), neg_all=float(np.mean(negf)),
                 gnorm_late=float(np.mean(gn[-q5:] or [np.nan])), beta_final=1.0 / al, n_nonfinite=bad[0],
                 amp_skips=op.n_overflow, n_updates=steps * epochs)
    return pi


PROJ = dict(self=proj_self, wdce=proj_wdce, ppo=proj_ppo, dtm=proj_dtm, sdpo=proj_sdpo,
            dmpo=proj_dmpo)


def run_kind(spec, pi_old, Qfn, ctx_sampler, lam, stats, steps, cb, every, init):
    kw = {k: v for k, v in spec.items() if k not in ("kind", "steps", "every", "model", "sampler")}
    return PROJ[spec["kind"]](pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=cb, every=every, init=init, **kw)


def spec_tags(spec):
    st = spec.get("step", float("nan"))
    return dict(kind=spec["kind"], wmode=spec.get("wmode", "-"), wstep=float("nan") if st is None else st,
                eps0=spec.get("eps", float("nan")), temper=spec.get("temper") or 0.0, buf=spec.get("buf", 0),
                elbo=spec.get("elbo", 0.0), elbo_m=spec.get("elbo_m", 1), grp=spec.get("M", D_M),
                mix=spec.get("mix", "-"), n_sub=spec.get("n_sub") or 0, lr_used=spec.get("lr") or D_LR,
                hfrac=spec.get("hfrac", float("nan")), cv=spec.get("cv", float("nan")),
                rep_m=spec.get("rep", 0), cstr=spec.get("cstr", float("nan")))


# ====== F: DRAKES inverse folding — thiết kế chuỗi từ xương sống (Wang et al. ICLR'25; dữ liệu ProteinDPO) ==========
#  π_old = ProteinMPNN-FMIF pretrained của DRAKES (kiến trúc ProteinMPNN, Dauparas et al. 2022, MIT; biến thể masked
#  diffusion / flow-matching của Campbell & Yim, MIT). reward = oracle ddG 'ft' (HỘP ĐEN, KHÔNG dùng gradient);
#  oracle 'eval' (huấn luyện trên tập khác) dùng để BÁO CÁO -> Pred-ddG, giống hệt cách DRAKES chống hack reward.
#  Kiến trúc + bộ lấy mẫu ở đây được viết lại THUẦN torch và đã ĐỐI CHIẾU TỪNG BƯỚC với mã nguồn chính thức
#  (drakes_protein/fmif/model_utils.py, fmif/fm_utils.py, oracle/orc_utils.py, eval_ft.py — MIT License) rồi kiểm
#  bằng cách tái tạo đúng số đã công bố (xem KIỂM PIPELINE trong log).
#  Mã ở các module: kiến trúc FMIF -> fmif/model.py, oracle ddG -> protein_oracle/oracle.py, tải dữ liệu + PDB + băng
#  xương sống -> dataloader_proteindpo.py (nạp checkpoint/pickle gốc bằng unpickler giới hạn, utils.py).
assert F_ALPHA == dl.F_ALPHA and (F_MASK, F_VOCAB) == (21, 22)


# ------------------------------- băng xương sống + chính sách -------------------------------
class FBank:
    """Mọi protein (train + valid + test) trong MỘT băng trên một thiết bị, đệm tới F_K.
       X [n,K,4,3] (N,CA,C,O) | mask [n,K] | ridx [n,K] (−100 ở đệm, như featurize gốc) | nat [n,K] | L [n]."""

    def __init__(s, X, mask, ridx, nat, L, names, split):
        s.X, s.mask, s.ridx, s.nat, s.L, s.names, s.split = X, mask, ridx, nat, L, names, split

    def to(s, dev):
        return FBank(s.X.to(dev), s.mask.to(dev), s.ridx.to(dev), s.nat.to(dev), s.L.to(dev), s.names, s.split)


class FPolicy(nn.Module):
    """Giao diện net(c, x) -> logits [B, F_K, 21] mà LÕI thuật toán cần. c = chỉ số protein [B]; x = chuỗi hiện tại
       (21 = MASK). Bộ mã hoá chỉ phụ thuộc xương sống nên chạy MỘT LẦN cho mỗi protein KHÁC NHAU trong lô rồi
       nhân bản — rẻ hơn ~30× so với chạy cả lô (gradient vẫn chảy đúng qua phép lấy chỉ số).
       Vị trí ĐỆM (ngoài chiều dài thật) bị ÉP thành khối xác suất 1 ở token 0: log-prob = 0 CHÍNH XÁC, nên
       KL_path, trọng số đường ρ, số hạng ELBO và gradient ở đó đều bằng 0 — đệm hoàn toàn trơ. Đệm cũng không
       ảnh hưởng vị trí thật: mọi protein có L ≥ 33 > k_neighbors = 30 và _dist đẩy đệm xuống cuối, nên không vị
       trí thật nào có láng giềng đệm."""

    def __init__(s, net, bank):
        super().__init__()
        s.net, s.bank = net, bank
        s.K, s.A, s.blk, s.amp = F_K, F_MASK, F_BLK, F_AMP
        pad = torch.full((F_MASK,), -1e9)
        pad[0] = 0.0
        s.register_buffer("pad_lg", pad)

    def forward(s, c, x):
        u, inv = torch.unique(c, return_inverse=True)
        mk = s.bank.mask[u]
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(s.amp and x.is_cuda)):
            h_V, h_E, E_idx = s.net.encode(s.bank.X[u], mk, s.bank.ridx[u])
            lg = s.net.decode(h_V[inv], h_E[inv], E_idx[inv], x, mk[inv])
        return torch.where((mk[inv] < 0.5).unsqueeze(-1), s.pad_lg, lg[..., :F_MASK].float())


def f_prepare():
    """Chuẩn bị MỘT lần ở luồng chính (xem dataloader_proteindpo.prepare): trọng số + 3 pickle + PDB -> băng xương sống."""
    dl.prepare(DATA_DIR, CACHE, F_K, log_fn=log, warns=WARNS)


def _find_w(fn):
    """File trọng số (tên ngắn trong F_RAW): DATA_DIR / data_and_model của repo / output cache / /kaggle/input."""
    return dl.find_raw(fn, DATA_DIR, CACHE)


class FProblem:
    """π_old (FMIF pretrained), 2 oracle ddG (ft = mục tiêu huấn luyện, eval = báo cáo) và băng xương sống
       trên MỘT thiết bị."""

    def __init__(s, dev):
        s.dev = dev
        b = torch.load(_FCACHE["bank_path"], map_location="cpu", weights_only=False)
        s.bank = FBank(b["X"], b["mask"], b["ridx"], b["nat"], b["L"], b["names"], b["split"]).to(dev)
        s.idx = {sp: torch.tensor([i for i, v in enumerate(b["split"]) if v == sp], dtype=torch.long, device=dev)
                 for sp in ("train", "valid", "test")}
        s.pi_old = s.model("if_pre")
        s.orc = {}
        for k in ("ft", "eval"):
            p = _find_w(f"orc_{k}.pt")
            m = FOracle(k_neighbors=F_KNN)
            m.load_state_dict(_f_sd(p), strict=True)
            m.requires_grad_(False)
            s.orc[k] = m.to(dev).eval()
        s.stats = dict(n_prot=len(b["names"]), n_train=int(s.idx["train"].numel()),
                       n_test=int(s.idx["test"].numel()), L_min=int(b["L"].min()), L_max=int(b["L"].max()),
                       L_mean=float(b["L"].float().mean()))

    def model(s, key):
        fn = F_MODELS[key]
        p = _find_w(fn)
        sd = _f_sd(p)
        m = FMIF(k_neighbors=F_KNN, has_w_s_ft=any(k.startswith("W_s_ft") for k in sd))
        m.load_state_dict(sd, strict=True)
        return FPolicy(m, s.bank).to(s.dev).eval()

    @torch.no_grad()
    def score(s, c, a, which, bs=None):
        """reward hộp đen: oracle ddG trên (xương sống c, chuỗi a). Vị trí đệm bị loại khi gộp trung bình và
           không bao giờ là láng giềng của vị trí thật -> không ảnh hưởng điểm."""
        bs = bs or F_ORC_B
        out = []
        for i in range(0, c.shape[0], bs):
            cc, aa = c[i:i + bs], a[i:i + bs]
            out.append(s.orc[which].score(s.bank.X[cc], aa, s.bank.mask[cc], s.bank.ridx[cc]))
        return torch.cat(out)

    def seqrec(s, c, a):
        mk = s.bank.mask[c]
        return (((a == s.bank.nat[c]).float() * mk).sum(1) / mk.sum(1).clamp(min=1.0))


F_PROB = {}


def get_prot(dev):
    with keylock(("prot", str(dev))):
        if str(dev) not in F_PROB:
            t0 = time.time()
            F_PROB[str(dev)] = FProblem(dev)
            log(f"[DRAKES] nạp FMIF + 2 oracle lên {dev} trong {time.time() - t0:.0f}s")
    return F_PROB[str(dev)]


def f_amp_check(P):
    """Kiểm fp16 một lần trên GPU (lấy mẫu + 1 bước GradScaler + so log-xác suất fp16 với fp32).
       Lỗi hoặc lệch > 0.1 nats/vị trí -> TẮT AMP (fp32, chậm hơn nhưng an toàn)."""
    global F_AMP
    if not (F_AMP and P.dev.type == "cuda"):
        return
    try:
        c = P.idx["train"][:4].repeat_interleave(4)
        pi = copy.deepcopy(P.pi_old)
        a, lw, lrK, _ = sample_q(pi, P.pi_old, c, DEF_EPS, keep=True, mix="path")
        op = _Opt(pi, F_LR)
        op.zero()
        op.backward(elbo_nll(pi, c, a).mean())
        g = op.step()
        x0 = a.masked_fill(torch.rand(a.shape, device=P.dev) < 0.5, F_MASK)
        with torch.no_grad():
            l16 = F.log_softmax(P.pi_old(c, x0), -1)
            P.pi_old.amp = False
            l32 = F.log_softmax(P.pi_old(c, x0), -1)
            P.pi_old.amp = True
        err = float((l16 - l32).abs()[x0 == F_MASK].max())
        ok = bool(torch.isfinite(lw).all() and torch.isfinite(lrK).all()) and err < 0.1
        log(f"[DRAKES] kiểm AMP fp16: lệch log-prob tối đa so với fp32 = {err:.1e} | chuẩn grad {g:.3g} -> "
            + ("DÙNG fp16" if ok else "TẮT fp16"))
        if not ok:
            raise RuntimeError("AMP không đạt")
    except Exception:
        log("[DRAKES] AMP lỗi -> chạy fp32:\n" + traceback.format_exc())
        F_AMP = False
        for Pp in F_PROB.values():
            Pp.pi_old.amp = False


@torch.no_grad()
def fm_sample(net, c, steps=None, min_t=None, temp=None):
    """Bộ lấy mẫu CHÍNH THỨC của DRAKES protein (fmif/fm_utils.py Interpolant.sample): flow matching thời gian
       liên tục, bước Euler với nhiễu Gumbel, TRẢ VỀ pred_aatypes_1 = argmax của dự đoán ở bước CUỐI (không phải
       điểm cuối quỹ đạo). Dùng để KIỂM PIPELINE khớp số đã công bố — không dùng để huấn luyện.
       Lưu ý: log_softmax trên 22 cột rồi gạt cột MASK ra, sau khi chia temp và chuẩn hoá lại, BẰNG ĐÚNG
       log_softmax trên 21 cột chữ cái (hằng số logZ triệt tiêu) -> dùng logits 21 cột của FPolicy là đủ."""
    steps = steps or F_FM_STEPS
    min_t = F_FM_MIN_T if min_t is None else min_t
    temp = F_FM_TEMP if temp is None else temp
    B, K, dev = c.shape[0], net.K, c.device
    at = torch.full((B, K), F_MASK, dtype=torch.long, device=dev)
    ts = torch.linspace(min_t, 1.0, steps)
    t1 = float(ts[0])
    pred1 = at
    for i in range(1, steps):
        t2 = float(ts[i])
        dt = t2 - t1
        lp = F.log_softmax(net(c, at), -1)                      # [B,K,21]
        pred1 = lp.argmax(-1)
        pl = lp / temp
        pl = pl - torch.logsumexp(pl, -1, keepdim=True)
        un = at != F_MASK
        q = torch.zeros(B, K, F_MASK + 1, device=dev)
        q[..., :F_MASK] = torch.where(un.unsqueeze(-1),
                                      F.one_hot(at.clamp(max=F_MASK - 1), F_MASK).to(pl.dtype) * dt, pl.exp() * dt)
        q[..., F_MASK] = 1.0 - t2
        gn = 1e-10 - (torch.rand_like(q) + 1e-10).log()
        cf = un.long()
        at = (at * cf + (q / gn).argmax(-1) * (1 - cf)).long()
        t1 = t2
    return pred1


@torch.no_grad()
def f_app_ll(net, c, a, reps=None):
    """App-Log-Lik: ELBO any-order của chuỗi a dưới net, TB trên `reps` mức che ngẫu nhiên (đơn vị: nats/chuỗi)."""
    reps = reps or F_LL_REPS
    tot = torch.zeros(a.shape[0], device=a.device)
    for _ in range(reps):
        mp, mc = elbo_mask(a, net.K)
        tot += elbo_lp(net, c, a, mp, mc)
    return tot / reps


@torch.no_grad()
def eval_F(net, P, lam, seed, full, sampler="block", nper=None):
    """nper chuỗi cho MỖI protein TEST (DRAKES dùng 128). reward = oracle 'ft' (mục tiêu huấn luyện, TB);
       ddg_med = median oracle 'eval' (= Pred-ddG của DRAKES — oracle khác tập, chống hack reward);
       pos_frac = %(ddG > 0); seqrec = độ phục hồi chuỗi so với wild-type; div = Hamming TB/L giữa cặp chuỗi
       CÙNG một protein; KL_path = KL(π_θ‖π_old) trên đường F_K/F_BLK bước (chính xác theo kỳ vọng — chỉ sampler
       'block' của ta); J_low = reward − λ·KL_path."""
    nper = nper or F_EVAL_NPER
    dev = P.dev
    ca = P.idx["test"].repeat_interleave(nper)
    with _fork(dev, 777 + seed):
        xs, kls = [], []
        for i in range(0, ca.shape[0], F_EVAL_B):
            c = ca[i:i + F_EVAL_B]
            if sampler == "block":
                x, kl = sample_kl(net, P.pi_old, c)
            else:
                x, kl = fm_sample(net, c), torch.zeros(c.shape[0], device=dev)
            xs.append(x); kls.append(kl)
        x, kl = torch.cat(xs), torch.cat(kls)
        ll = torch.cat([f_app_ll(P.pi_old, ca[i:i + F_EVAL_B], x[i:i + F_EVAL_B])
                        for i in range(0, ca.shape[0], F_EVAL_B)]) if full else None
    rf, rv = P.score(ca, x, "ft"), P.score(ca, x, "eval")
    rec = P.seqrec(ca, x)
    divs, uqs = [], []
    for j in range(P.idx["test"].shape[0]):
        g = x[j * nper:(j + 1) * nper]
        L = int(P.bank.L[P.idx["test"][j]])
        if g.shape[0] > 1:
            ne = (g[:, None, :L] != g[None, :, :L]).float().sum(-1)
            divs.append(float((ne.sum() - ne.diagonal().sum()) / (g.shape[0] * (g.shape[0] - 1) * L)))
        uqs.append(torch.unique(g, dim=0).shape[0] / g.shape[0])
    d = dict(reward=float(rf.mean()), reward_med=float(rf.median()), ddg_med=float(rv.median()),
             ddg_mean=float(rv.mean()), pos_frac=float((rv > 0).float().mean()), seqrec=float(rec.mean()),
             hack=float((rf - rv).mean()), div=float(np.mean(divs)) if divs else float("nan"),
             uniq=float(np.mean(uqs)), n_eval=int(x.shape[0]))
    if sampler == "block":
        d.update(KL_path=float(kl.mean()), J_low=float(rf.mean() - lam * kl.mean()))
    if ll is not None:
        d["app_ll"] = float(ll.median())
    return d, x


def _safe_name(s):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s)


# ---------------------------- ASHA: dung som cau hinh te (s2) ----------------------------
#  SHA (Karnin+ 2013; Jamieson & Talwalkar 2016) / ASHA (Li+ 2020, MLSys). Dung duoc NGUYEN VEN
#  vi file da danh gia san moi EVERY buoc -> rung co san, KHONG can checkpoint.
#  Ban BAT DONG BO: moi job so diem cua no voi cac job DA ghi diem o cung rung + cung lam;
#  chua du SHA_ETA diem thi cho di tiep (dung luat ASHA). Chi ap cho kind="self".
#  Diem xep hang = reward (co o MOI moc eval). Chon cau hinh CUOI CUNG lam ngoai bang
#  results.jsonl theo SO COT THANG SDPO — khong nhet nguong cua ho vao day cho do sinh loi.
SHA_ON = True
SHA_RUNGS = (188, 376)
SHA_ETA = 2
_SHA_LOCK = threading.Lock()
_SHA_PATH = os.path.join(OUT, "sha.json")


class _ShaStop(Exception):
    """Tin hieu dung som — bat trong ham chay job, KHONG de lan ra run_jobs (khong phai loi)."""


def _sha_promote(lam, name, seed, step, score):
    """Ghi diem vao bang rung roi tra True neu duoc di tiep. Loi bat ky -> cho di tiep (an toan)."""
    try:
        if score is None or not np.isfinite(float(score)):
            return True
        key = "l%s_r%d" % (lam, step)
        with _SHA_LOCK:
            try:
                with open(_SHA_PATH) as f:
                    t = json.load(f)
            except Exception:
                t = {}
            prev = list(t.get(key, []))
            t.setdefault(key, []).append([name, int(seed), float(score)])
            with open(_SHA_PATH, "w") as f:
                json.dump(t, f)
        if len(prev) < SHA_ETA:
            log("[ASHA] rung %d l=%s: moi co %d diem -> cho %s di tiep" % (step, lam, len(prev), name))
            return True
        vals = sorted(float(z[2]) for z in prev)
        thr = vals[len(vals) - max(1, int(math.ceil(len(vals) / float(SHA_ETA))))]
        ok = float(score) >= thr
        log("[ASHA] rung %d l=%s %s: reward %.4f vs nguong %.4f (top 1/%d cua %d) -> %s"
            % (step, lam, name, float(score), thr, SHA_ETA, len(prev), "DI TIEP" if ok else "DUNG"))
        return ok
    except Exception:
        log("ASHA loi, cho di tiep:\n" + traceback.format_exc())
        return True


def _save_samples_fm(x, lam, name, seed):
    """s2: mau sinh boi sampler flow-matching cua DRAKES -> de job C1 gap ESMFold."""
    try:
        os.makedirs(os.path.join(OUT, "samples_fm"), exist_ok=True)
        np.save(os.path.join(OUT, "samples_fm", f"F_l{lam}_{_safe_name(name)}_s{seed}.npy"),
                x.to(torch.uint8).cpu().numpy())
    except Exception:
        log("Khong luu duoc mau FM:\n" + traceback.format_exc())


def _save_samples(x, lam, name, seed):
    try:
        os.makedirs(os.path.join(OUT, "samples"), exist_ok=True)
        np.save(os.path.join(OUT, "samples", f"F_l{lam}_{_safe_name(name)}_s{seed}.npy"),
                x.to(torch.uint8).cpu().numpy())
        SAMP.append((lam, name, seed))
    except Exception:
        log("Không lưu được mẫu:\n" + traceback.format_exc())


def run_F(dev, lam, name, spec, seed, scale=1.0, with_ckpt=True):
    """Một cấu hình trên bài inverse folding. π_old = FMIF pretrained; reward = oracle ddG 'ft' (kcal/mol, hộp đen);
       ngữ cảnh huấn luyện = F_NCTX xương sống TRAIN lấy ngẫu nhiên KHÔNG lặp mỗi lô, M chuỗi/xương sống;
       đánh giá LUÔN trên 12 xương sống TEST (không bao giờ huấn luyện trên chúng)."""
    P = get_prot(dev)
    t0 = time.time()
    if spec["kind"] == "ref":
        d, x = eval_F(P.pi_old if spec["model"] == "if_pre" else P.model(spec["model"]), P, lam, seed, True,
                      sampler=spec["sampler"])
        d.update(part="F", ver=VER, method=name, lam=lam, seed=seed, step=0, round=0, calls=0,
                 train_time=time.time() - t0, job_min=(time.time() - t0) / 60, sampler=spec["sampler"],
                 **spec_tags(spec))
        if with_ckpt:
            _save_samples(x, lam, name, seed)
        return [d]
    sc = lambda v: max(1, int(round(v * scale)))
    steps = sc(spec["steps"])
    every = sc(spec["every"]) if with_ckpt else 10 ** 9
    Qtrue = CountQ(lambda c, a: P.score(c, a, "ft"))
    seed_all(seed, dev)
    ntr = P.idx["train"].shape[0]
    ctx_sampler = lambda k: P.idx["train"][torch.randperm(ntr, device=dev)[:k]]
    rows, clock, last = [], dict(t0=time.time(), eval=0.0), {}

    def cb(step, pi, **extra):
        te = time.time()
        d, x = eval_F(pi, P, lam, seed, full=(step == 0 or step == steps))
        if G1_FM and step == steps and spec["kind"] == "self":
            dm, xm = eval_F(pi, P, lam, seed, True, sampler="fm")
            d.update({(k + "@fm"): v for k, v in dm.items()})
            _save_samples_fm(xm, lam, name, seed)
            log(f"[s2 fm] {name} l={lam} s{seed}: ddg_med {dm.get('ddg_med'):.3f}"
                f" | pos_frac {dm.get('pos_frac'):.3f}")
        clock["eval"] += time.time() - te
        d.update(extra)
        d.update(part="F", ver=VER, method=name, lam=lam, seed=seed, step=step, round=0, calls=Qtrue.calls,
                 train_time=time.time() - clock["t0"] - clock["eval"], sampler="block", **spec_tags(spec))
        rows.append(d)
        last["x"] = x
        if (SHA_ON and spec["kind"] == "self" and step in SHA_RUNGS and step < steps
                and not _sha_promote(lam, name, seed, step, d.get("reward"))):
            raise _ShaStop(step)

    stats = {}
    _sha_at = 0
    try:
        pi = run_kind(spec, P.pi_old, Qtrue, ctx_sampler, lam, stats, steps, cb if with_ckpt else None, every, P.pi_old)
    except _ShaStop as _e:
        pi, _sha_at = None, int(_e.args[0])
        log(f"[ASHA] DUNG SOM {name} l={lam} s{seed} tai buoc {_sha_at}/{steps}")
        SKIPS.append(f"ASHA dung som: {name} l={lam} s{seed} @ {_sha_at}/{steps}")
    if pi is not None and with_ckpt and (not rows or rows[-1]["step"] != steps):
        cb(steps, pi)
    for row in rows:
        row.update({k: v for k, v in stats.items() if k not in row})
        row["job_min"] = (time.time() - t0) / 60
        row["sha_stop"] = _sha_at
    if with_ckpt and pi is not None:
        _save_samples(last["x"], lam, name, seed)
        if seed == SEEDS[0]:
            try:
                os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
                torch.save({k: v.detach().cpu() for k, v in pi.net.state_dict().items()},
                           os.path.join(OUT, "models", f"F_l{lam}_{_safe_name(name)}_s{seed}.pt"))
            except Exception:
                log("Không lưu được mô hình:\n" + traceback.format_exc())
    return rows


# ------------------------- scRMSD (ESMFold) — giai đoạn PHỤ, có bảo hiểm --------------------------
#  Chạy SAU khi mọi job đã xong và kết quả đã ghi ra đĩa, nên mọi thất bại ở đây KHÔNG làm mất kết quả chính.
#  scRMSD = RMSD của nguyên tử CA giữa cấu trúc ESMFold dự đoán cho chuỗi thiết kế và xương sống gốc (sau khi
#  chồng khít tối ưu bằng Kabsch). DRAKES công bố median scRMSD; ở đây mẫu ÍT hơn nhiều (ngân sách GPU) nên con số
#  chỉ dùng để đối chiếu thứ tự, và điều đó được ghi vào HẠN CHẾ của paper.
def _kabsch_rmsd(A, B):
    """RMSD sau chồng khít tối ưu (Kabsch). A, B: [L,3] numpy."""
    A = A - A.mean(0); B = B - B.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    dd = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, dd])
    R = U @ D @ Vt
    return float(np.sqrt(((A @ R - B) ** 2).sum(-1).mean()))


def _esmfold(dev):
    """Nạp ESMFold (bản thuần PyTorch trong transformers — KHÔNG cần openfold/biên dịch CUDA)."""
    import subprocess
    try:
        from transformers import AutoTokenizer, EsmForProteinFolding
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "transformers>=4.30",
                        "accelerate"], check=False, timeout=900)
        from transformers import AutoTokenizer, EsmForProteinFolding
    tok = AutoTokenizer.from_pretrained(F_ESMFOLD)
    m = EsmForProteinFolding.from_pretrained(F_ESMFOLD, low_cpu_mem_usage=True)
    m = m.to(dev).eval()
    if dev.type == "cuda":
        m.esm = m.esm.half()
        m.trunk.set_chunk_size(64)
    return tok, m


def f_scrmsd_phase():
    """Tính scRMSD cho các mẫu đã lưu của acc này, trong ngân sách F_SCRMSD_BUDGET lần gập và thời gian còn lại."""
    if not F_SCRMSD or not SAMP:
        return
    el = (time.time() - T_START[0]) / 3600
    if el > MAX_HOURS - F_SCRMSD_RESERVE:
        log(f"[scRMSD] bỏ qua: đã chạy {el:.1f} giờ, không còn đủ {F_SCRMSD_RESERVE} giờ dự phòng.")
        WARNS.append("scRMSD bị bỏ vì hết thời gian (ghi vào HẠN CHẾ)")
        return
    dev = DEVICES[0]
    t0 = time.time()
    try:
        P = get_prot(dev)
        tok, fold = _esmfold(dev)
        log(f"[scRMSD] nạp ESMFold trong {time.time() - t0:.0f}s | {_mem(dev)}")
        te = P.idx["test"]
        nper = max(1, F_SCRMSD_BUDGET // max(1, len(SAMP) * te.shape[0]))
        log(f"[scRMSD] {len(SAMP)} cấu hình × {te.shape[0]} protein × {nper} chuỗi"
            f" = {len(SAMP) * te.shape[0] * nper} lần gập (ngân sách {F_SCRMSD_BUDGET})")
        rows = []
        for lam, name, seed in SAMP:
            p = os.path.join(OUT, "samples", f"F_l{lam}_{_safe_name(name)}_s{seed}.npy")
            if not os.path.exists(p):
                continue
            x = torch.from_numpy(np.load(p)).long()
            npr = te.shape[0]
            if x.shape[0] % npr:
                continue
            per = x.shape[0] // npr
            vals = []
            for j in range(npr):
                gi = int(te[j])
                L = int(P.bank.L[gi])
                ref = P.bank.X[gi, :L, 1, :].float().cpu().numpy()      # CA gốc
                for r in range(min(nper, per)):
                    sq = "".join(F_ALPHA[int(t)] for t in x[j * per + r, :L])
                    try:
                        with torch.no_grad():
                            inp = tok([sq.replace("X", "A")], return_tensors="pt", add_special_tokens=False)
                            out = fold(**{k: v.to(dev) for k, v in inp.items()})
                        #  CA là chỉ số 1 trong CẢ hai cách biểu diễn atom14 và atom37 của OpenFold.
                        if "positions" in out:
                            pos = out["positions"][-1, 0, :, 1, :]
                        else:
                            pos = out["final_atom_positions"][0, :, 1, :]
                        pos = pos.float().cpu().numpy()
                        if pos.shape[0] == L:
                            vals.append(_kabsch_rmsd(pos, ref))
                        elif not vals:
                            log(f"[scRMSD] shape lạ {pos.shape} (L={L}) -> bỏ")
                    except Exception:
                        log("[scRMSD] lỗi một chuỗi:\n" + traceback.format_exc())
                if (time.time() - T_START[0]) / 3600 > MAX_HOURS - 0.15:
                    raise TimeoutError("hết thời gian phiên")
            if vals:
                r = dict(part="F", ver=VER, method=name, lam=lam, seed=seed, step=-1, round=9,
                         scrmsd=float(np.median(vals)), scrmsd_lt2=float(np.mean([v < 2.0 for v in vals])),
                         n_fold=len(vals))
                save_row(r); rows.append(r)
                log(f"[scRMSD] {name} λ={lam} s{seed}: median {r['scrmsd']:.3f} Å"
                    f" | <2Å {100 * r['scrmsd_lt2']:.0f}% | n={len(vals)}")
        log(f"[scRMSD] xong {len(rows)} cấu hình trong {(time.time() - t0) / 60:.1f} phút."
            f" Công bố (DRAKES): pretrained {F_PUB['pretrained'][3]:.3f} Å, DRAKES {F_PUB['DRAKES'][3]:.3f} Å.")
    except Exception as e:
        log("[scRMSD] BỎ (không ảnh hưởng kết quả chính):\n" + traceback.format_exc())
        WARNS.append(f"scRMSD bỏ: {type(e).__name__}: {str(e)[:160]} (ghi vào HẠN CHẾ)")
    finally:
        try:
            del fold
        except Exception:
            pass
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ------------------------------- TỔNG HỢP ------------------------------------
def _order(d, part, lam):
    """Tên phương pháp theo thứ tự JOBS (bỏ trùng), chỉ những tên có trong JOBS của (phần, λ) và có dữ liệu."""
    names = list(dict.fromkeys(n for p, l, n, *_ in JOBS if p == part and l == lam))
    present = set(d.method)
    return [n for n in names if n in present]


def _winpivot(dl, metrics, ref, order):
    """Bảng 'k/n (Δ TB)': số seed phương pháp TỐT HƠN ref (low=True: thấp là tốt)."""
    import pandas as pd
    out = {}
    for met, low in metrics:
        if met not in dl:
            continue
        p = dl.pivot_table(index="seed", columns="method", values=met)
        if ref not in p:
            continue
        col = {}
        for m in order:
            if m == ref or m not in p:
                continue
            dd = (p[m] - p[ref]).dropna()
            if len(dd):
                col[m] = f"{int(((dd < 0) if low else (dd > 0)).sum())}/{len(dd)} ({dd.mean():+.3f})"
        out[met] = col
    return pd.DataFrame(out)


def _at_calls(cur, order, met, marks):
    import pandas as pd
    tab = {}
    for m in order:
        vals = []
        for mk in marks:
            v = []
            for sd, gs in cur[cur.method == m].groupby("seed"):
                if met not in gs:
                    continue
                gs = gs[gs[met].notna()].sort_values("calls")
                if len(gs) and gs.calls.min() <= mk <= gs.calls.max():
                    v.append(float(np.interp(mk, gs.calls, gs[met])))
            vals.append(np.mean(v) if v else np.nan)
        tab[m] = vals
    return pd.DataFrame(tab, index=[f"{mk // 1000}k" for mk in marks]).T


def _show(title, t, nd=4):
    if t is not None and len(t):
        log(title)
        log(t.round(nd).to_string() if hasattr(t, "round") else t.to_string())


def _pipeline_check(fin):
    """Luật chốt TRƯỚC: với bộ lấy mẫu flow-matching CHÍNH THỨC của DRAKES (50 bước, min_t=1e-2, temp=0.1;
       12 protein test × 128 chuỗi), Pred-ddG lệch ≤ max(25%, 0.15 kcal/mol), %(ddG>0) lệch ≤ 10 điểm % và
       (riêng pretrained, nơi DRAKES có công bố) seq-recovery lệch ≤ 5 điểm % -> pipeline KHỚP.
       Đã tái tạo cục bộ trên CPU trước khi phát hành: pretrained −0.473 / 38.2% / 44.3%; DRAKES +1.109 / 86.9%."""
    rows, ok = [], {}
    for key, name in (("pretrained", "REF:pretrained@fm"), ("DRAKES", "REF:DRAKES@fm"),
                      ("DRAKES(α=0)", "REF:DRAKES(α=0)@fm")):
        g = fin[fin.method == name]
        if not len(g):
            continue
        r, pub = g.iloc[0], F_PUB[key]
        dd = (r.ddg_med - pub[0]) / max(abs(pub[0]), 1e-9)
        dp = float(r.pos_frac) - pub[1]
        good = bool(abs(r.ddg_med - pub[0]) <= max(PUB_TOL[0] * abs(pub[0]), PUB_ABS) and abs(dp) <= PUB_TOL[1])
        if pub[2] == pub[2]:
            good = good and bool(abs(float(r.seqrec) - pub[2]) <= PUB_TOL[2])
        if key != "DRAKES(α=0)":
            ok[key] = good
        rows.append(f"  {key:12s}: Pred-ddG {r.ddg_med:+.3f} (công bố {pub[0]:+.3f}, lệch {100 * dd:+.0f}%)"
                    f" | %(ddG>0) {100 * r.pos_frac:.1f}% (công bố {100 * pub[1]:.1f}%, lệch {100 * dp:+.1f} điểm)"
                    f" | seq-rec {100 * r.seqrec:.1f}%"
                    + (f" (công bố {100 * pub[2]:.1f}%)" if pub[2] == pub[2] else "")
                    + f" | App-LL {r.get('app_ll', float('nan')):.1f}"
                    + ("" if key == "DRAKES(α=0)" else f" -> {'khớp' if good else 'KHÔNG khớp'}"))
    if rows:
        log("\n----- KIỂM PIPELINE (bộ lấy mẫu flow-matching 50 bước của DRAKES, 12 protein × 128 chuỗi) -----")
        for ln in rows:
            log(ln)
        if len(ok) == 2:
            log(f">>> KIỂM PIPELINE: {'KHỚP' if all(ok.values()) else 'KHÔNG KHỚP — sửa pipeline trước khi so'}"
                f" (luật: Pred-ddG lệch ≤ max({100 * PUB_TOL[0]:.0f}%, {PUB_ABS}), %(ddG>0) lệch ≤"
                f" {100 * PUB_TOL[1]:.0f} điểm %, seq-rec lệch ≤ {100 * PUB_TOL[2]:.0f} điểm %).")


def _calib(dl, cur, lam, order):
    """Hiệu chỉnh cho D2: mỗi cấu hình huấn luyện — KL đã đi, reward, J, ESS, ổn định, thời gian (TB seed); J_best = J_low
       tốt nhất trên các điểm kiểm tra (TB seed); mốc = mô hình có sẵn qua sampler của ta."""
    import pandas as pd
    tr = [m for m in order if not m.startswith("REF")]
    if not tr:
        return
    rows = {}
    cols = ["KL_path", "reward", "ddg_med", "J_low", "ESS_late", "essK_all", "essB_late", "n_nonfinite", "amp_skips",
            "job_min"]
    for m in tr:
        g = dl[dl.method == m]
        if not len(g):
            continue
        row = {c: float(g[c].mean()) for c in cols if c in g}
        jb, cb_ = [], []
        for _, h in cur[(cur.method == m) & (cur.step > 0)].groupby("seed"):
            h = h.sort_values("calls")
            jb.append(float(h.J_low.max())); cb_.append(float(h.calls.values[int(np.argmax(h.J_low.values))]))
        row.update(J_best=np.mean(jb) if jb else np.nan, calls_at_Jbest=np.mean(cb_) if cb_ else np.nan, n_seed=len(g))
        rows[m] = row
    for m in ("REF:pretrained", "REF:DRAKES", "REF:DRAKES(α=0)"):
        g = dl[dl.method == m]
        if len(g):
            rows[m] = {c: float(g[c].mean()) for c in ("KL_path", "reward", "ddg_med", "J_low") if c in g}
    _show(f"----- HIỆU CHỈNH (λ={lam}): J_best = J_low tốt nhất trên các điểm kiểm tra; job_min = phút/job thật; REF = mốc"
          f" (sampler của ta) -----", pd.DataFrame(rows).T, nd=3)


def _cell(p, m, bases, low):
    """Một ô bảng thắng/thua. p: bảng seed × phương pháp. '✓' = TB tốt hơn MỌI đối thủ có dữ liệu VÀ cách đối thủ mạnh hơn
       ≥ 1 sai số chuẩn của hiệu (GHÉP CẶP theo seed nếu ≥ 2 seed chung: sd(Δ)/√n — seed cố định bài/khởi tạo; nếu không:
       √(s²_m/n_m + s²_b/n_b)); '≈' = |Δ| < sai số đó (hoà trong nhiễu seed); '✗' = còn lại.
       (k/n) = số seed (ghép theo seed) tốt hơn đối thủ mạnh hơn."""
    if m not in p:
        return None
    x = p[m].dropna()
    bv = {b: p[b].dropna() for b in bases if b in p and p[b].notna().any()}
    if not len(x) or not bv:
        return None
    means = {b: float(v.mean()) for b, v in bv.items()}
    best = (min if low else max)(means, key=means.get)
    diff = float(x.mean()) - means[best]
    dd = (p[m] - p[best]).dropna()
    if len(dd) >= 2:
        se = float(dd.std()) / math.sqrt(len(dd))
    else:
        se = math.sqrt((x.var() / len(x) if len(x) > 1 else 0.0) + (bv[best].var() / len(bv[best]) if len(bv[best]) > 1 else 0.0))
    k = int(((dd < 0) if low else (dd > 0)).sum())
    if abs(diff) < se:
        mark = "≈"
    elif all((float(x.mean()) < v) if low else (float(x.mean()) > v) for v in means.values()):
        mark = "✓"
    else:
        mark = "✗"
    return f"{mark} {float(x.mean()):.3g} ({k}/{len(dd)})"


def _tally(t):
    t.insert(0, "✓/≈/✗", ["/".join(str(sum(str(v).startswith(c) for v in r if isinstance(v, str))) for c in "✓≈✗")
                           for _, r in t.iterrows()])
    return t


D_SCORE = (("J_low", 0), ("reward", 0), ("ddg_med", 0), ("pos_frac", 0), ("seqrec", 0), ("KL_path", 1))
# (App-LL chỉ hiển thị, không chấm ✓/✗: cao hơn chuỗi thật KHÔNG phải tốt hơn — chuỗi lặp/đơn điệu có App-LL rất cao)


def _rising(cur, m, lam):
    """Số seed kiểm tra mà J_low của m ở điểm cuối CAO HƠN ở 75% ngân sách (nội suy theo số lần gọi)."""
    up, n = 0, 0
    for sd, g in cur[(cur.method == m) & (cur.lam == lam) & cur.seed.isin(TEST_SEEDS) & (cur.step > 0)].groupby("seed"):
        g = g.sort_values("calls")
        if len(g) < 2:
            continue
        n += 1
        up += int(float(g.J_low.iloc[-1]) > float(np.interp(0.75 * g.calls.max(), g.calls, g.J_low)))
    return up, n


def _p1_frontier(test, sel, lam):
    """Thước đo PHỤ chính thức (luật p1-4): reward (ft) tốt nhất ở các điểm kiểm tra có KL_path ≤ ngân sách,
       TB trên TEST_SEEDS — so các phương pháp ĐÃ CHỌN ở CÙNG mức KL đã tiêu."""
    import pandas as pd
    out = {}
    for m in sel:
        vals = []
        for kb in D_KL_BUDGETS:
            v = [g[g.KL_path <= kb].reward.max() for _, g in test[test.method == m].groupby("seed")]
            v = [x for x in v if x == x]
            vals.append(np.mean(v) if v else np.nan)
        out[m] = vals
    if out:
        _show(f"----- λ={lam}: BIÊN REWARD–KL trên seed mới (reward tốt nhất khi KL_path ≤ ngân sách; TB seed) -----",
              pd.DataFrame(out, index=[f"KL≤{k}" for k in D_KL_BUDGETS]).T, nd=3)


def _p1_decide(d):
    """Luật chốt trước ở p1 (xem đầu file): chọn trên TUNE_SEEDS, so trên TEST_SEEDS với CẢ 5 họ đối thủ."""
    import pandas as pd
    if not len(d):
        return
    fin = d.sort_values("step").groupby(["lam", "method", "seed"]).tail(1)
    log("\n############ F1 (protein) — QUYẾT ĐỊNH THEO LUẬT CHỐT TRƯỚC ############")
    log(f"Chọn mỗi họ = J_low TB cao nhất trên seed {list(TUNE_SEEDS)} (riêng từng λ). Bảng so CHỈ trên seed MỚI"
        f" {list(TEST_SEEDS)}; ✓ = tốt hơn CẢ NĂM đối thủ đã chọn VÀ cách đối thủ mạnh nhất ≥ 1 sai số chuẩn ghép cặp.")
    verdict = {}
    for lam in D_LAMS:
        dl = fin[fin.lam == lam]
        tune, test = dl[dl.seed.isin(TUNE_SEEDS)], dl[dl.seed.isin(TEST_SEEDS)]
        chosen = {}
        log(f"\n----- λ={lam}: CHỈNH trên seed {list(TUNE_SEEDS)} — J_low TB (n = số seed có); [*] = được chọn -----")
        for fam, names in FAM.items():
            m = {n: (float(tune[tune.method == n].J_low.mean()), int((tune.method == n).sum())) for n in names
                 if (tune.method == n).any()}
            if not m:
                continue
            full = {n: v for n, v in m.items() if v[1] == len(TUNE_SEEDS)}
            pool = full or m
            chosen[fam] = max(pool, key=lambda n: pool[n][0])
            log(f"  {fam:5s}: " + ", ".join(f"{n}{' [*]' if n == chosen[fam] else ''} {v[0]:.3f} (n={v[1]})"
                                            for n, v in m.items()))
        if "SELF" not in chosen or len(chosen) < 2:
            log("  thiếu dữ liệu chỉnh ở acc này -> chưa so (kết luận khi gộp các acc)")
            continue
        bases = [chosen[f] for f in ("PPO", "WDCE", "DTM", "SDPO", "DMPO") if f in chosen]
        grp = [chosen["SELF"]] + ([FROZEN_D] if FROZEN_D != chosen["SELF"] and (test.method == FROZEN_D).any() else [])
        out = {}
        for m in grp:
            row = {}
            for met, low in D_SCORE:
                if met in test:
                    c = _cell(test.pivot_table(index="seed", columns="method", values=met), m, bases, bool(low))
                    if c is not None:
                        row[met] = c
            out[m + (" [đã chọn]" if m == chosen["SELF"] else " [cấu hình d2]")] = row
        pj = test.pivot_table(index="seed", columns="method", values="J_low")
        have = [c for c in [chosen["SELF"], *bases] if c in pj]
        ncom = len(pj[have].dropna()) if len(have) == 1 + len(bases) else 0
        if out and any(out.values()):
            sb = _tally(pd.DataFrame(out).T)
            _show(f"\n===== F1 λ={lam}: BẢNG THẮNG/THUA trên seed mới. Đối thủ đã chọn: {', '.join(bases)}"
                  f" ({ncom} seed chung). CHÍNH: J_low; còn lại PHỤ (KL_path: thấp = tốt) =====", sb)
            sb.to_csv(os.path.join(OUT, f"table_F1_board_l{lam}.csv"))
        allsel = [chosen[f] for f in FAM if f in chosen]
        cols = [c for c in ("J_low", "reward", "ddg_med", "pos_frac", "seqrec", "app_ll", "KL_path") if c in test]
        ref = test[test.method.str.startswith("REF") & ~test.method.str.contains("@")]
        _show(f"----- λ={lam}: TB trên seed mới, CÁC CẤU HÌNH ĐÃ CHỌN (mốc REF:DRAKES dùng gradient reward — chỉ"
              f" tham khảo) -----",
              pd.concat([test[test.method.isin(allsel)], ref]).groupby("method")[cols].mean().reindex(
                  [m for m in allsel + sorted(set(ref.method))]).dropna(how="all"), nd=3)
        _p1_frontier(d[(d.lam == lam) & d.seed.isin(TEST_SEEDS) & (d.step > 0)], allsel, lam)
        c = out.get(chosen["SELF"] + " [đã chọn]", {}).get("J_low")
        if c is not None and ncom == len(TEST_SEEDS):
            verdict[lam] = c[0]
        else:
            log(f"  λ={lam}: mới có {ncom}/{len(TEST_SEEDS)} seed kiểm tra chung ở acc này -> chưa kết luận ô J_low")
    log("\n===== F1 — KẾT LUẬN (luật chốt trước; ĐIỂM DỪNG của CẢ phần thực nghiệm) =====")
    if len(verdict) < len(D_LAMS):
        log("  Chưa đủ dữ liệu ở acc này (mỗi acc chỉ có một phần) — kết luận khi gộp CẢ các acc.")
        return
    marks = [verdict[l] for l in D_LAMS]
    log("  Ô J_low: " + " | ".join(f"λ={l}: {verdict[l]}" for l in D_LAMS)
        + f"  ->  {marks.count('✓')}✓ / {marks.count('≈')}≈ / {marks.count('✗')}✗")
    log("  Theo luật: KHÔNG thêm biến thể, KHÔNG thêm λ. Ô ≈ hoặc ✗ vào mục HẠN CHẾ của paper.")
    if marks.count("✗") == 0 and marks.count("✓") >= 1:
        log(">>> SELF-TM giữ được lợi thế trên bài CÓ ĐIỀU KIỆN thứ hai -> phần thực nghiệm của paper đã xong.")
    elif marks.count("✗") == 0:
        log(">>> HOÀ với baseline mạnh nhất đã chỉnh ở mọi λ -> paper phải dựa vào lý thuyết + bài nhỏ + biên KL;"
            " ghi rõ là hoà trên protein.")
    else:
        log(f">>> THUA ở {marks.count('✗')}/{len(D_LAMS)} λ trên bài protein. Ghi thẳng vào paper (không chạy thêm):"
            " nêu rõ ở λ nào baseline nào mạnh hơn, và lợi thế còn lại của ta là gì (bài DNA / biên KL / bài nhỏ /"
            " lý thuyết).")


def summarize_F(d):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(d):
        return
    log("\n############ DRAKES inverse folding (12 xương sống TEST; π_old = FMIF pretrained của DRAKES) ############")
    log("reward = oracle ddG 'ft' (mục tiêu huấn luyện, TB, kcal/mol) | ddg_med = median oracle ddG 'eval'"
        " (= Pred-ddG của DRAKES — oracle huấn luyện trên tập KHÁC: chống hack reward) | pos_frac = %(ddG > 0) |"
        " seqrec = độ phục hồi chuỗi so với wild-type | app_ll = median ELBO any-order dưới π_old (App-Log-Lik) |"
        " KL_path = KL(π_θ‖π_old) trên đường 40 bước (chính xác theo kỳ vọng) | J_low = reward − λ·KL_path (CAO ="
        " tốt; MỤC TIÊU THẬT) | div = Hamming TB/L giữa cặp chuỗi CÙNG protein | uniq = % chuỗi khác nhau |"
        " hack = TB(ft − eval) | scrmsd = median RMSD CA so với xương sống gốc (ESMFold; mẫu ít — chỉ so thứ tự).")
    log("REF:* = mô hình có sẵn (đánh giá lại): pretrained, DRAKES (α=0.001, CÓ gradient reward — KHÔNG phải hộp"
        " đen), DRAKES(α=0) (không KL). '@fm' = bộ lấy mẫu flow-matching của DRAKES — để KIỂM pipeline:")
    for k, v in F_PUB.items():
        log(f"   công bố {k:12s}: Pred-ddG {v[0]:+.3f} | %(ddG>0) {100 * v[1]:.1f}%"
            + (f" | seq-rec {100 * v[2]:.1f}%" if v[2] == v[2] else " | seq-rec —")
            + f" | scRMSD {v[3]:.3f} Å")
    sc = d[d["round"] == 9] if "round" in d else d.iloc[:0]
    d = d[d["round"] != 9] if "round" in d else d
    fin = d.sort_values("step").groupby(["lam", "method", "seed"]).tail(1)
    _pipeline_check(fin)
    if len(sc):
        _show("----- scRMSD (ESMFold; median Å và % < 2 Å; n_fold = số lần gập) -----",
              sc.groupby(["lam", "method"])[["scrmsd", "scrmsd_lt2", "n_fold"]].mean(), nd=3)
        fin = fin.merge(sc.groupby(["lam", "method", "seed"])[["scrmsd", "scrmsd_lt2"]].mean().reset_index(),
                        on=["lam", "method", "seed"], how="left")
    cols = [c for c in ["reward", "reward_med", "ddg_med", "ddg_mean", "pos_frac", "seqrec", "app_ll", "KL_path",
                        "J_low", "div", "uniq", "hack", "scrmsd", "calls", "ESS_late", "essK_all", "essB_late",
                        "neg_all", "gnorm_late", "alpha_late", "n_nonfinite", "amp_skips", "job_min"] if c in fin]
    allt = []
    for lam in sorted(set(fin.lam)):
        order = _order(fin[fin.lam == lam], "F", lam)
        dl = fin[(fin.lam == lam) & fin.method.isin(order)]
        if not len(dl):
            continue
        log(f"\n===== protein λ={lam} (β cuối = {1 / lam:.0f}) =====")
        t = dl.groupby("method")[cols].mean().reindex(order)
        t.insert(t.columns.get_loc("J_low") + 1, "J_low_sd", dl.groupby("method").J_low.std().reindex(order))
        t["n_seed"] = dl.groupby("method").size().reindex(order)
        _show("----- Điểm cuối (TB seed) -----", t, nd=3)
        allt.append(t.assign(lam=lam))
        _calib(dl, d[d.lam == lam], lam, order)
        mets = [("J_low", 0), ("reward", 0), ("ddg_med", 0), ("pos_frac", 0), ("seqrec", 0), ("app_ll", 0),
                ("KL_path", 1), ("div", 0)]
        tr = [m for m in order if not m.startswith("REF")]
        if REF_D in tr:
            _show(f"----- So cặp theo seed với {REF_D}: 'k/n (Δ TB)' = số seed TỐT HƠN (KL_path: thấp hơn; còn"
                  f" lại: cao hơn) -----", _winpivot(dl[dl.method.isin(tr)], mets, REF_D, tr))
        cur = d[(d.lam == lam) & d.method.isin(tr)]
        for met in ("J_low", "reward", "ddg_med", "KL_path", "pos_frac", "seqrec"):
            if met in cur and cur[met].notna().any():
                _show(f"----- {met} tại CÙNG số lần gọi reward thật -----", _at_calls(cur, tr, met, F_CALL_MARKS),
                      nd=3)
        fr = {}
        for m in tr:
            vals = []
            for kb in F_KL_BUDGETS:
                v = [g[g.KL_path <= kb].reward.max() for _, g in cur[cur.method == m].groupby("seed")]
                v = [x for x in v if x == x]
                vals.append(np.mean(v) if v else np.nan)
            fr[m] = vals
        if fr:
            _show("----- BIÊN REWARD–KL: reward (ft) tốt nhất ở mọi điểm kiểm tra có KL_path ≤ ngân sách (TB seed)"
                  " -----", pd.DataFrame(fr, index=[f"KL≤{k}" for k in F_KL_BUDGETS]).T, nd=3)
    if allt:
        pd.concat(allt).to_csv(os.path.join(OUT, "table_F_final.csv"))
    try:
        lams = sorted(set(fin.lam))
        fig, axs = plt.subplots(3, len(lams), figsize=(8 * len(lams), 16), squeeze=False)
        cmap = plt.get_cmap("tab10")
        for j, lam in enumerate(lams):
            order = _order(fin[fin.lam == lam], "F", lam)
            tr = [m for m in order if not m.startswith("REF")]
            cur = d[(d.lam == lam) & d.method.isin(tr)]
            for i, m in enumerate(tr):
                g = cur[cur.method == m].groupby("step")[["calls", "reward", "KL_path", "J_low", "ddg_med"]].mean()
                g = g.sort_values("calls")
                axs[0, j].plot(g.KL_path, g.reward, "o-", ms=3, lw=1, label=m, color=cmap(i % 10))
                axs[1, j].plot(g.calls, g.J_low, "-", lw=1.2, label=m, color=cmap(i % 10))
                axs[2, j].plot(g.calls, g.ddg_med, "-", lw=1.2, label=m, color=cmap(i % 10))
            ref = fin[(fin.lam == lam) & fin.method.str.startswith("REF") & ~fin.method.str.contains("@")]
            for m, g in ref.groupby("method"):
                axs[0, j].scatter(g.KL_path.mean(), g.reward.mean(), marker="*", s=120, color="k")
                axs[0, j].annotate(m, (g.KL_path.mean(), g.reward.mean()), fontsize=7)
            axs[0, j].set_xscale("symlog", linthresh=1.0)
            axs[0, j].set_xlabel("KL_path(π_θ‖π_old)"); axs[0, j].set_ylabel("reward (oracle ddG 'ft')")
            axs[0, j].set_title(f"protein λ={lam}: biên reward–KL (trên-trái = tốt)"); axs[0, j].legend(fontsize=7)
            axs[1, j].set_xlabel("số lần gọi reward"); axs[1, j].set_ylabel("J_low = reward − λ·KL — cao = tốt")
            axs[2, j].axhline(F_PUB["DRAKES"][0], ls=":", color="k", lw=1, label="DRAKES công bố")
            axs[2, j].axhline(F_PUB["pretrained"][0], ls="--", color="gray", lw=1, label="pretrained công bố")
            axs[2, j].set_xlabel("số lần gọi reward"); axs[2, j].set_ylabel("Pred-ddG (median oracle eval)")
            axs[1, j].legend(fontsize=7); axs[2, j].legend(fontsize=7)
        fig.tight_layout()
        p = os.path.join(OUT, "partF.png")
        fig.savefig(p, dpi=100)
        log(f"Đã lưu {p}")
    except Exception as e:
        log("Lỗi vẽ F:\n" + traceback.format_exc())
        WARNS.append(f"vẽ hình F lỗi: {type(e).__name__}: {str(e)[:200]} (tại {_where(e)})")


def summarize():
    import pandas as pd
    df = pd.DataFrame(RESULTS)
    if df.empty:
        log("Không có kết quả."); return
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.max_rows", 300)
    df.to_csv(os.path.join(OUT, "results.csv"), index=False)
    dF = df[df.part == "F"]
    dD = dF[dF["round"] != 9] if "round" in dF else dF          # bỏ dòng scRMSD khỏi bảng quyết định
    for fn, src in ((summarize_F, dF), (_p1_decide, dD)):
        try:
            fn(src.copy())
        except Exception as e:
            log(f"Lỗi tổng hợp ({fn.__name__}):\n" + traceback.format_exc())
            WARNS.append(f"tổng hợp {fn.__name__} lỗi: {type(e).__name__}: {str(e)[:200]} (tại {_where(e)})")
    log(f"\nĐã lưu trong {OUT}: results.csv / results.jsonl, log.txt, table_F_final.csv,"
        f" table_F1_board_*.csv, partF.png, samples/, models/, cache/")


# ------------------------------- CHẠY ----------------------------------------
RUNNERS = dict(F=run_F)


def save_row(r):
    with RES_LOCK:
        RESULTS.append(r)
        try:
            with open(os.path.join(OUT, "results.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")
        except Exception:
            log(f"LỖI ghi results.jsonl ({r.get('method')} s{r.get('seed')} bước {r.get('step')}) | {_mem()}\n"
                + traceback.format_exc())


def _load_prev():
    """Kết quả cũ (ver ∈ ACCEPT_VERS) từ thư mục kết quả và /kaggle/input. Bỏ trùng.
       Dòng hỏng (vd. phiên trước bị giết giữa lúc ghi) bị bỏ riêng, KHÔNG làm mất cả file."""
    rows, seen = [], set()
    paths = [os.path.join(OUT, "results.jsonl")] + glob.glob("/kaggle/input/**/results*.jsonl", recursive=True)
    for d in RESULT_DIRS:                    # --results-dir (mặc định outputs/ khi --merge)
        paths += sorted(glob.glob(os.path.join(d, "**", "results*.jsonl"), recursive=True))
    paths = list(dict.fromkeys(os.path.abspath(p) for p in paths))
    for p in paths:
        if not os.path.exists(p):
            continue
        try:
            nbad = 0
            with open(p, encoding="utf-8") as fh:
                for i, ln in enumerate(fh, 1):
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        nbad += 1
                        if nbad <= 3:
                            log(f"[kết quả cũ] {p} dòng {i} hỏng, bỏ qua: {ln[:100]!r}")
                        continue
                    if r.get("ver") not in ACCEPT_VERS:
                        continue
                    k = (r.get("part"), r.get("lam"), r.get("method"), r.get("seed"), r.get("step"), r.get("round"))
                    if k not in seen:
                        seen.add(k); rows.append(r)
            if nbad:
                WARNS.append(f"{p}: {nbad} dòng hỏng bị bỏ qua")
        except Exception:
            log(f"Không đọc được {p}:\n" + traceback.format_exc())
    return rows


def _job_key(kw):
    return (kw["part"], kw["name"])          # thời gian không phụ thuộc λ


def run_jobs(jobs):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    total = len(jobs)
    RUNSTAT["total"] += total

    def worker(dev):
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        tid = threading.get_ident()
        while True:
            try:
                label, kw = q.get_nowait()
            except queue.Empty:
                return
            el = time.time() - T_START[0]
            need = EST.get(_job_key(kw), 0.0) * 1.1
            if el + need > MAX_HOURS * 3600:
                log(f"BỎ QUA {label}: đã chạy {el / 3600:.1f} giờ + ước lượng {need / 3600:.2f} giờ > MAX_HOURS={MAX_HOURS}"
                    f" (chạy tiếp ở phiên sau)")
                SKIPS.append(label)
                continue
            t0, kind = time.time(), None
            STATUS[tid] = dict(label=label, t0=t0, t_step=t0)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            log(f"▶ {label} trên {dev}" + (f" (ước lượng ~{need / 1.1 / 60:.0f} phút)" if need else ""))
            try:
                rows = RUNNERS[kw["part"]](dev, kw["lam"], kw["name"], kw["spec"], kw["seed"])
                for r in rows:
                    save_row(r)
                last = rows[-1]
                keys = [k for k in ("calls", "reward", "ddg_med", "pos_frac", "seqrec", "app_ll", "KL_path", "J_low", "div",
                                    "ESS_late", "essK_all", "essB_late", "gnorm_late") if k in last and last[k] == last[k]]
                with RES_LOCK:
                    RUNSTAT["ok"] += 1
                    n = RUNSTAT["ok"]
                pk = f" đỉnh {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.2f} GB" if dev.type == "cuda" else ""
                nb, na = last.get("n_nonfinite", 0), last.get("amp_skips", 0)
                log(f"[{n}/{total}] {label} | " + " ".join(f"{k}={last[k]:.4g}" for k in keys)
                    + (f" | BỎ {nb} bước NaN/Inf" if nb else "") + (f" | fp16 tràn số {na} bước (bình thường)" if na else "")
                    + f" | {time.time() - t0:.0f}s | {dev}{pk} | tổng {(time.time() - T_START[0]) / 3600:.2f} giờ")
                _check_rows(label, rows)
            except Exception as e:
                kind = _job_failed(label, kw, dev, e)
            finally:
                STATUS.pop(tid, None)
            if kind is not None:                     # dọn bộ nhớ (ngoài khối except: traceback đã được giải phóng)
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                if kind == "fatal":
                    log(f"Worker {dev} DỪNG (ngữ cảnh CUDA hỏng); {q.qsize()} job còn lại cho thiết bị khác.")
                    return

    ths = [threading.Thread(target=worker, args=(d,)) for d in DEVICES]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def _d1_rows():
    """f1 là đợt ĐẦU TIÊN của bài protein -> không có kết quả gói sẵn. (Ở các đợt DNA, hàm này trả về kết quả
       của đợt trước đã nhúng vào file để không cần gắn input.)"""
    return []


def _shards(done):
    """Chia job CHƯA có kết quả D1 cho NSHARD acc theo tham lam (job đắt trước, vào acc nhẹ nhất). Chỉ phụ thuộc danh
       sách JOBS + kết quả D1 gói sẵn -> mọi acc tính ra CÙNG cách chia, không trùng job. Trả ({job: acc}, tải mỗi acc)."""
    cand = sorted({(p, l, n, sd): _cost(sp) for p, l, n, pr, sp, seeds in JOBS for sd in (SEEDS if seeds is None else seeds)
                   if (p, l, n, sd) not in done}.items(), key=lambda z: (-z[1], str(z[0])))
    load, own = [0.0] * NSHARD, {}
    for key, c in cand:
        k = min(range(NSHARD), key=lambda i: (load[i], i))
        load[k] += c
        own[key] = k
    return own, load


def main():
    d1 = _d1_rows()
    d1_done = {(r.get("part"), r.get("lam"), r.get("method"), r.get("seed")) for r in d1}
    own, load = _shards(d1_done)
    prev = _load_prev() if RESUME else []
    seen_k = {(r.get("part"), r.get("lam"), r.get("method"), r.get("seed"), r.get("step"), r.get("round"))
              for r in prev}
    prev += [r for r in d1 if (r.get("part"), r.get("lam"), r.get("method"), r.get("seed"), r.get("step"),
                               r.get("round")) not in seen_k]
    open(os.path.join(OUT, "results.jsonl"), "w").close()
    done = set()
    for r in prev:
        save_row(r)
        done.add((r.get("part"), r.get("lam"), r.get("method"), r.get("seed")))
    for p, l, n, pr, sp, seeds in JOBS:
        EST[(p, n)] = _cost(sp) * 60
    log(f"===== SELF-TM {VER} (DRAKES inverse folding — bài thực nghiệm thứ ba) | thiết bị {DEVICES} |"
        f" QUICK={QUICK} | torch {torch.__version__} | seeds {SEEDS} | SHARD {SHARD}/{NSHARD} =====")
    _env_info()
    threading.Thread(target=_heartbeat, args=(_HB_STOP,), daemon=True, name="heartbeat").start()
    if prev:
        vc = {}
        for r in prev:
            vc[r.get("ver")] = vc.get(r.get("ver"), 0) + 1
        log(f"NẠP KẾT QUẢ CŨ: {len(prev)} dòng {vc} ({len(done)} job đã xong — job cùng tên sẽ KHÔNG chạy lại).")
    jobs, seen = [], set()
    for part, lam, name, prio, spec, seeds in JOBS:
        if prio > MAX_PRIO:
            continue
        for sd in (SEEDS if seeds is None else seeds):
            if (part, lam, name, sd) in done or (part, lam, name, sd) in seen:
                continue
            if SHARD is not None and own.get((part, lam, name, sd), 0) != SHARD:
                continue
            seen.add((part, lam, name, sd))
            jobs.append(((prio, -_cost(spec), sd), (f"[{part} λ={lam} p{prio}] {name} s{sd}",
                                                    dict(part=part, lam=lam, name=name, spec=spec, seed=sd))))
    jobs.sort(key=lambda j: j[0])                  # job dài trước -> 2 GPU xong gần cùng lúc
    jobs = [j[1] for j in jobs]
    if SHARD is not None:
        log(f"SHARD = {SHARD}/{NSHARD}: acc này chạy {len(jobs)} job (tải mỗi acc, GPU-giờ: "
            + ", ".join(f"{x / 60:.1f}" for x in load) + "). Bảng cuối log chỉ gồm phần của acc này — gửi"
            " log/results của CẢ các acc để phân tích gộp.")
    log(f"Còn {len(jobs)} job (ưu tiên 1 -> {MAX_PRIO}): " + "; ".join(lb for lb, _ in jobs[:12])
        + (" ..." if len(jobs) > 12 else ""))
    if jobs:
        t0 = time.time()
        STATUS[threading.get_ident()] = dict(label="chuẩn bị dữ liệu DRAKES protein", t0=t0, t_step=t0)
        f_prepare()
        P = get_prot(DEVICES[0])
        f_amp_check(P)
        STATUS.pop(threading.get_ident(), None)
        st = P.stats
        log(f"[DRAKES] sẵn sàng sau {time.time() - t0:.0f}s | {st['n_prot']} xương sống"
            f" ({st['n_train']} train / {st['n_test']} test) | độ dài {st['L_min']}–{st['L_max']}"
            f" (TB {st['L_mean']:.1f}; đệm tới {F_K}) | {_mem()}")
        tot = sum(EST[_job_key(kw)] for _, kw in jobs)
        log(f"Ước lượng: ~{tot / 3600:.1f} GPU-giờ -> ~{tot / 3600 / len(DEVICES):.1f} giờ trên"
            f" {len(DEVICES)} thiết bị (MAX_HOURS={MAX_HOURS})")
        run_jobs(jobs)
    try:
        f_scrmsd_phase()
    except Exception:
        log("Lỗi giai đoạn scRMSD (bỏ qua):\n" + traceback.format_exc())
    try:
        summarize()
    except Exception as e:
        log("Lỗi khi tổng hợp:\n" + traceback.format_exc())
        WARNS.append(f"tổng hợp lỗi: {type(e).__name__}: {str(e)[:200]} (tại {_where(e)})")
    _final_report()
    log(f"Xong sau {(time.time() - T_START[0]) / 60:.1f} phút")



_HB_STOP = threading.Event()
try:
    main()
except BaseException as _e:          # cả KeyboardInterrupt (bấm Stop) và lỗi ngoài job (vd. không tải được dữ liệu)
    log(f"\nCHƯƠNG TRÌNH DỪNG BẤT THƯỜNG sau {(time.time() - T_START[0]) / 60:.1f} phút: {type(_e).__name__}: "
        f"{str(_e)[:500]}\n  tại {_where(_e)}\n  bộ nhớ: {_mem()}\n" + traceback.format_exc())
    FAILS.append(("CHƯƠNG TRÌNH", f"{type(_e).__name__}: {str(_e)[:200]}", _where(_e)))
    _final_report()
