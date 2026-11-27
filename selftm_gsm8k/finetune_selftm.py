# =============================================================================
#  SELF-TM s2g: CÙNG GIAO THỨC s2 (file protein/DNA), ĐỔI BÀI THÀNH GSM8K CHO MÔ HÌNH NGÔN NGỮ DIFFUSION.
#  MỘT FILE, không argument: `python finetune_selftm.py` (chạy local trên PC Windows; vẫn chạy được trên Kaggle).
#  Bố cục repo (giống DRAKES): dataloader_gsm8k.py (dữ liệu), models/qwen3_mdlm.py (mô hình), oracle.py (reward).
#  Tham số dòng lệnh (--shard, --merge, --quick, --data-dir, --out, …): python finetune_selftm.py -h. Xem README.md.
#  Tự nhận thiết bị: GPU NVIDIA (CUDA) > CPU. Trên GPU dùng fp16 (autocast + GradScaler). Cần Internet lần đầu (tải mô hình
#  ~1,2 GB và GSM8K, có cache trong %USERPROFILE%\.cache\huggingface và ..\data_and_model\gsm8k).
#  Cài đặt (PowerShell / cmd):
#     1) torch BẢN CUDA: chọn lệnh ở https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA). Bản `pip install torch`
#        mặc định trên Windows là bản CPU, sẽ KHÔNG thấy GPU. Kiểm: python -c "import torch; print(torch.cuda.is_available())"
#     2) pip install transformers huggingface_hub safetensors numpy pandas matplotlib
#  Kết quả: .\outputs\hupo_results_s2g  (log.txt, results.jsonl, sha.json, samples\, models\). Chạy lại lệnh cũ sẽ TIẾP TỤC (RESUME).
#
#  ---- CHẠY LOCAL TRÊN WINDOWS (bản này) ----
#   • Một máy, không chia acc: SHARD = None, NSHARD = 1. Nhiều GPU NVIDIA thì mỗi GPU một luồng job, như trên Kaggle.
#   • CHẠY NHIỀU PHIÊN: mỗi phiên tối đa MAX_HOURS = 10 giờ. Gần hết giờ, job đang chạy LƯU trạng thái (ckpt/) rồi dừng;
#     chạy lại ĐÚNG lệnh cũ thì job dở chạy tiếp từ lô đã lưu, job xong không chạy lại. Ngoài ra lưu mỗi G_CKPT_MIN phút.
#   • KẾ HOẠCH (plan.json): phiên đầu đo tốc độ rồi chọn số cấu hình S2 và số lô/job sao cho TỔNG khoảng G_TOTAL_HOURS
#     giờ, giữ ≥ G_MIN_STEPS lô/job. Các phiên sau dùng lại plan.json (không đo lại) để mọi job cùng ngân sách.
#   • fp16: trọng số gốc fp16, LoRA fp32; CUDA dùng autocast + GradScaler (như bản Kaggle). Bước kiểm AMP đầu chương trình
#     so log-prob fp16 với fp32; lệch > 0.1 hoặc lỗi thì tự chuyển fp32.
#   • KHÔNG có GPU NVIDIA (GPU AMD/Intel: PyTorch trên Windows không dùng được qua CUDA) -> chạy CPU fp32. CPU KHÔNG có
#     phép nhân fp16 nhanh nên fp16 trên CPU chậm hơn fp32; chỉ hợp để kiểm mã (QUICK = True), không hợp để chạy thật.
#   • F_CHUNK, F_EVAL_B tự chọn theo VRAM (≥ 16 GB: 32/64; ≥ 10 GB: 16/32; nhỏ hơn: 8/16). Riêng replay buffer của cấu hình
#     buf = 32 chiếm ~4 GB VRAM (xác suất ảnh chụp fp16, thuộc LÕI); GPU 8 GB nên đặt G_NCFG nhỏ hoặc theo dõi bộ nhớ.
#   • Log và kết quả ghi UTF-8 (tiếng Việt hiển thị đúng trên console Windows; nếu console vẫn lỗi font, mở log.txt).
#   • Bước đo tốc độ chỉ chạy một lô thu nhỏ (1 bài × 8 mẫu) rồi nhân lên, nên rẻ hơn bản Kaggle.
#
#  ---- CẤU HÌNH CHỈNH CHO GSM8K (chỉ cấu hình bài/tính toán; LÕI toán của mọi phương pháp và 18 cấu hình S2 giữ nguyên) ----
#   g-1 λ: F_LAMS = (0.125, 0.5) thay cho (0.00625, 0.0125). Lý do: reward GSM8K là 0/1, nên đích có dạng đóng
#       π*(đúng) = p·e^{1/λ} / (p·e^{1/λ} + 1 − p) với p = độ chính xác của π_old. Ở λ = 0.00625 và 0.0125, e^{1/λ} ≈ e^160
#       và e^80: cả hai đích đều là "π_old CHỈ trên lời giải đúng", nên hai ô λ gần như trùng nhau và KL hầu như không
#       vào J. Với p ≈ 0.2–0.3: λ = 0.125 cho π*(đúng) ≈ 0.996–0.998 (vẫn chế độ tilt mạnh như s2), λ = 0.5 cho ≈ 0.65–0.75
#       (chế độ vừa, KL thật sự cân với reward). Đây là cùng lập luận "λ theo biên độ reward" của file f1.
#       Muốn đúng λ của s2 thì đặt lại F_LAMS = (0.00625, 0.0125).
#   g-2 Đánh giá ở bước 0 của MỌI job là đánh giá π_old (LoRA B = 0 cho hàm GIỐNG TỪNG BIT, cùng hạt RNG) -> tính MỘT
#       lần, dùng lại (cùng số, chỉ tiết kiệm thời gian). Job REF:pretrained cũng dùng lại kết quả này.
#   g-3 G_EVAL_NP = 128 bài cho đánh giá giữa chừng (sai số chuẩn ~4 điểm % ở p ≈ 0.3), 384 bài ở điểm cuối. Ở ngân sách
#       nhỏ, đánh giá chiếm phần lớn thời gian job; điểm cuối (số báo cáo) giữ nguyên cỡ.
#   g-4 F_CHUNK, F_EVAL_B tự chọn theo RAM/VRAM (chỉ là cỡ khúc; loss và mẫu không đổi). Attention GQA không nhân bản K/V
#       khi torch hỗ trợ (enable_gqa), cùng phép tính, ít bộ nhớ hơn.
#
#  ---- QUY ƯỚC: CHỈ ĐỔI BÀI, KHÔNG ĐỔI THIẾT LẬP ----
#   GIỮ NGUYÊN VĂN từ file s2 protein (so từng dòng bằng diff):
#     • toàn bộ LÕI thuật toán: rollout, sample_kl, sample_q, elbo_*, proj_self/wdce/ppo/dtm/sdpo/dmpo, _Opt, run_kind;
#     • mọi siêu tham số: SEEDS, F_STEPS=750, F_EVERY=94, F_NCTX=4, F_M=32 (128 mẫu/lô), F_NSUB=6, F_LR=1e-4,
#       DEF_EPS=0.2, PPO_EPOCHS/CLIP, F_LAMS=(0.00625, 0.0125), F_CALL_MARKS, F_KL_BUDGETS, MAX_HOURS, NSHARD;
#     • 18 cấu hình S2 (lưới LHS) và đúng tên của chúng; 3 họ baseline + lưới của chúng; ASHA (rung 188/376, η=2);
#     • thước đo: reward, KL_path (chính xác theo kỳ vọng), J_low = reward − λ·KL_path, ESS, biên reward-KL.
#   ĐỔI (đều thuộc về "bài", không thuộc về thuật toán):
#     • π_old = Qwen3-0.6B masked diffusion LM (dLLM, A2D-MDLM v0.1), prompt = một bài toán GSM8K;
#     • reward = 1 nếu đáp số sinh ra đúng đáp số GSM8K, 0 nếu sai (HỘP ĐEN, không gradient); đánh giá trên tập TEST;
#     • huấn luyện trên tập TRAIN (7473 bài), mỗi lô lấy F_NCTX=4 bài KHÁC NHAU × F_M=32 lời giải (như bài protein).
#
#  ---- CHỖ BUỘC PHẢI KHÁC (bắt nguồn từ kích thước bài, ghi rõ để khỏi hiểu nhầm) ----
#   (1) Từ vựng thu về V' (G_V token). Lõi lưu xác suất đầy đủ [n,T,k,A] cho mỗi mục của replay buffer, với A = 151936
#       thì mỗi mục nặng hàng chục GB. π_old' là π_old CHIA LẠI trên V' (softmax chỉ trên các cột của V'); V' chọn
#       từ DỮ LIỆU (tokenizer + lời giải GSM8K train), KHÔNG phụ thuộc GPU nên mọi acc có CÙNG V'. Mọi phương pháp và
#       mọi baseline dùng cùng π_old'. Phần khối lượng xác suất của π_old nằm trong V' được đo và ghi vào log.
#   (2) Tinh chỉnh bằng LoRA (r=16, trên q,k,v,o,gate,up,down), trọng số gốc đóng băng và CHIA SẺ giữa π_old và π_θ.
#       Khởi tạo B = 0 nên π_θ = π_old đúng từng bit ở bước 0. Dải lr của lưới S2 (2e-5 … 5e-4) là dải thường dùng
#       cho LoRA; với toàn bộ 0,6B tham số thì dải này quá lớn.
#   (3) Mc (xác suất ảnh chụp lúc sinh, dùng cho control variate) lưu fp16 trên GPU (MC_DTYPE) để buffer 32 mục vừa
#       bộ nhớ T4. Chỉ là cách lưu; công thức không đổi.
#   (4) F_CHUNK = 32 (bài protein: 96): chỉ là số trạng thái mỗi khúc forward/backward, gradient cộng dồn nên LOSS
#       KHÔNG ĐỔI; chỉ để vừa bộ nhớ với chuỗi dài ~300 token.
#   (5) F_K, F_BLK = 160, 4 -> T = 40 bước/đường, ĐÚNG bằng bài protein (40) nên F_NSUB = 6 vẫn là 15% số bước/đường.
#
#  ---- CHI PHÍ: ĐỌC KỸ TRƯỚC KHI CHẠY ----
#   Với thiết lập GỐC (750 lô × 128 mẫu, mỗi mẫu 40 bước × 2 lần forward một mô hình 0,6B trên chuỗi ~300 token),
#   MỘT job SELF tốn cỡ vài chục đến trăm giờ T4, hơn 36 job trong danh sách. Không có cách nào làm xong trong 12 giờ
#   Kaggle mà KHÔNG giảm số lô. Vì vậy file có G_SCALE:
#       G_SCALE = 1.0   đúng thiết lập gốc (job nào ước lượng không kịp MAX_HOURS sẽ bị BỎ QUA, như file gốc);
#       G_SCALE = None  (mặc định) TỰ ĐO tốc độ lúc đầu rồi chọn hệ số trên thang 1, 1/2, 1/4 ... 1/128 sao cho phần
#                       việc của acc này vừa MAX_HOURS. Chỉ nhân số lô (steps), every và rung ASHA; MỌI tham số khác
#                       giữ nguyên. Hệ số dùng được in thành BIỂN BÁO ở đầu log và ghi vào từng dòng kết quả (g_scale).
#       G_SCALE = 0.05  (ví dụ) ép một hệ số; nên đặt CÙNG một số cho mọi acc để kết quả so được với nhau.
#   Kết quả ở G_SCALE < 1 là phép thử giao thức ở ngân sách nhỏ, KHÔNG phải kết quả của ngân sách gốc.
#
#  ---- DANH SÁCH JOB ----
#   PLAN = "s2"       : đúng danh sách job của file s2 gốc (18 cấu hình S2 × 2 λ × seed 0) + 2 job mốc REF:pretrained.
#   PLAN = "s2+base"  : thêm 5 họ baseline (PPO, WDCE, DTM, SDPO, DMPO), mỗi họ 3 cấu hình của lưới gốc, cùng λ, seed 0.
#   Chia acc, RESUME, MAX_HOURS, nhật ký lỗi: như file gốc. Gộp nhiều acc: đặt MAX_PRIO = 0 và SHARD = None rồi gắn
#   results.jsonl của các acc làm input (không chạy job nào, chỉ in bảng).
#
#  ---- CHƯA KIỂM TRÊN GPU ----
#   File được kiểm trên CPU với mô hình Qwen3 ngẫu nhiên cỡ nhỏ: so số với transformers.Qwen3 (mặt nạ hai chiều),
#   chạy cả 7 loại job ở chế độ QUICK. Chưa chạy với trọng số thật và tokenizer thật. Đầu log có bước KIỂM PIPELINE
#   (so logit của ta với Qwen3 của transformers trên trọng số thật, đo độ lệch fp16) để bắt lỗi sớm.
# =============================================================================
import os, sys, gc, math, time, json, copy, threading, traceback, queue, glob, zlib, pickle, types, struct, base64
import faulthandler, platform, shutil, warnings, re, collections
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # phải đặt TRƯỚC khi import torch (chỉ có tác dụng trên Mac)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows: huggingface_hub cảnh báo khi không tạo được symlink
for _st in (sys.stdout, sys.stderr):        # console Windows mặc định cp1252/cp1258 -> ép UTF-8 để in tiếng Việt
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

# ------------------------------- DÒNG LỆNH + MODULE CỦA REPO -----------------------------
#  MỘT file cố định cho mọi account; phần việc chọn bằng tham số dòng lệnh (xem README.md):
#     python finetune_selftm.py --shard k     account thứ k (k = 0 … NSHARD-1)
#     python finetune_selftm.py               một máy chạy hết (cần nhiều phiên; RESUME tự chạy tiếp)
#     python finetune_selftm.py --merge       chỉ nạp kết quả của mọi account rồi tổng hợp (không chạy job)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import dataloader_gsm8k as dl
from models.qwen3_mdlm import G_LORA_R, G_T, LoRA, QBase, _rms
from oracle import g_correct
from dataloader_gsm8k import g_build_vocab


def _parse_cli():
    import argparse
    ap = argparse.ArgumentParser(description="SELF-TM trên GSM8K (Qwen3-0.6B masked diffusion LM) (xem README.md)",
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
QUICK = False           # True = bản siêu nhỏ, KHÔNG cần mạng (mô hình ngẫu nhiên + dữ liệu giả) để kiểm tra code
SEEDS = [0, 1, 2, 3, 4]
MAX_PRIO = 9            # chỉ chạy job có ưu tiên ≤ MAX_PRIO (1 = quan trọng nhất; danh sách job ở cuối CONFIG)
MAX_HOURS = 10.0        # giờ cho MỖI PHIÊN: gần hết giờ thì job đang chạy LƯU trạng thái và dừng; chạy lại lệnh để tiếp
RESUME = True           # bỏ qua job đã có kết quả (results*.jsonl trong thư mục kết quả hoặc /kaggle/input)
SHARD = None            # local: một thiết bị chạy hết. (Kaggle nhiều acc: 0 … NSHARD-1)
NSHARD = 1
VER = "s2g"
ACCEPT_VERS = ("s2g",)  # dùng lại kết quả của các phiên bản này (job cùng tên)
PLAN = "s2"             # "s2" | "s2+base" (xem đầu file)
G_SCALE = None          # None = tự chọn theo G_TOTAL_HOURS | 1.0 = thiết lập gốc (750 lô/job) | số khác = ép
G_TOTAL_HOURS = 50.0    # TỔNG giờ GPU cho cả thí nghiệm (cộng mọi phiên). Dùng khi lập kế hoạch lần đầu (plan.json)
G_CKPT_MIN = 60         # job SELF lưu trạng thái mỗi bao nhiêu phút (để mất điện / tắt máy không mất nhiều)
G_REPLAN = False        # True = bỏ plan.json cũ, đo tốc độ và lập kế hoạch lại (chỉ khi đổi máy / đổi ngân sách)
G_NCFG = None           # trần số cấu hình S2 (None = 18). Kế hoạch tự giảm số cấu hình nếu tổng giờ không đủ
G_MIN_STEPS = 48        # kế hoạch giữ ít nhất chừng này lô/job (bớt số cấu hình S2 thay vì bớt lô)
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

# --- huấn luyện chung (Y HỆT bài DNA / protein) ---
DEF_EPS = 0.2           # trộn phòng thủ q = (1−ε)π_θ̄ + ε π_old (trộn CẢ ĐƯỜNG, xem sample_q)
PPO_EPOCHS, PPO_CLIP = 4, 0.2

def _ram_gb():
    """RAM máy (GB): Windows GlobalMemoryStatusEx, Linux /proc/meminfo, macOS sysctl. Lỗi -> 16."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2 ** 30
        if sys.platform == "darwin":
            return int(os.popen("sysctl -n hw.memsize").read()) / 2 ** 30
        return int(open("/proc/meminfo").readline().split()[1]) / 2 ** 20
    except Exception:
        return 16.0


def _vram_gb():
    try:
        return min(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 2 ** 30
    except Exception:
        return 0.0


_RAM = _ram_gb()
_VRAM = _vram_gb()
_ACC = "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")

# --- G: GSM8K với Qwen3-0.6B masked diffusion (dLLM A2D-MDLM) ---
G_MODEL = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
#  Link GSM8K (G_TRAIN_URL, G_TEST_URL) và bố cục thư mục: dataloader_gsm8k.py. DATA_DIR đặt bằng --data-dir.
F_DIR = os.path.join(DATA_DIR, "gsm8k")   # GSM8K train/test
G_INSTR = "Solve the problem step by step, keeping the reasoning short. End with the final answer in \\boxed{}."
G_PL = 224              # prompt dài tối đa (token) sau khi dựng khuôn chat; bài dài hơn bị loại (log số bài bị loại)
G_V = 3072              # kích thước từ vựng thu gọn V' (xem (1) ở đầu file)
#  LoRA r = 16, α = 32: đặt cùng kiến trúc ở models/qwen3_mdlm.py (G_LORA_R, G_LORA_ALPHA được import ở đầu file).
F_K, F_BLK = 160, 4     # 160 token trả lời, mở 4 vị trí/bước -> 40 bước/đường (bằng bài protein)
F_NCTX, F_M = 4, 32     # 4 bài KHÁC NHAU × 32 lời giải = 128 lần gọi reward/lô (như bài protein)
F_LR = 1e-4
F_STEPS, F_EVERY = 750, 94       # 750 lô × 128 = 96k lần gọi reward - Y HỆT ngân sách các bài trước
F_NSUB = 6              # 6/40 = 15% bước/đường mỗi epoch (như bài protein)
G_EVAL_NP, G_EVAL_NP_FULL = 128, 384   # số bài TEST (cố định, cùng thứ tự) cho đánh giá giữa chừng / bước 0 và cuối (g-3)
F_EVAL_B = (64 if _VRAM >= 15 else 32 if _VRAM >= 10 else 16) if _ACC == "cuda" else (32 if _RAM >= 24 else 16)   # cỡ lô sinh lúc đánh giá
F_LL_REPS = 8           # số mức che để ước lượng App-Log-Lik (ELBO any-order dưới π_old)
F_CHUNK = (32 if _VRAM >= 15 else 16 if _VRAM >= 10 else 8) if _ACC == "cuda" else (16 if _RAM >= 24 else 8)   # trạng thái/khúc fwd-bwd (chỉ bộ nhớ)
F_AMP = True            # fp16 trên GPU NVIDIA; tự kiểm lúc đầu, lệch/lỗi -> fp32
G_TEST_FP16 = False     # True: ép đường fp16 không-autocast trên CPU (chỉ để kiểm mã)
G_CROSSCHECK = True     # so logit với transformers.Qwen3 (mặt nạ hai chiều) trên trọng số thật; lệch lớn -> cảnh báo
MC_DTYPE = torch.float16 if (_ACC != "cpu" or G_TEST_FP16) else torch.float32
F_CALL_MARKS = [24_000, 48_000, 72_000, 96_000]
F_KL_BUDGETS = [2, 5, 10, 15, 20, 25, 30, 40]
F_LAMS = (0.125, 0.5)   # g-1 (s2 gốc: (0.00625, 0.0125))
TUNE_SEEDS, TEST_SEEDS = (0, 1), (2, 3, 4)   # chọn cấu hình CHỈ bằng TUNE_SEEDS; bảng cuối CHỈ trên TEST_SEEDS
#  phút/job (CHỈ tỉ lệ giữa các họ có nghĩa; dùng để CHIA job cho các acc, y hệt file gốc). Giờ thật được đo lúc chạy.
EST_MIN = dict(self=205.0, ppo=86.0, wdce=68.0, ref=4.0, dtm=77.0, sdpo=110.0, dmpo=104.0)

#  LÕI thuật toán gọi các tên D_* nên ở đây đặt BÍ DANH trỏ sang tham số của bài này (không tham số nào đổi nghĩa).
D_CHUNK, D_LR, D_M, D_NCTX = F_CHUNK, F_LR, F_M, F_NCTX
D_LAMS, D_KL_BUDGETS, D_CALL_MARKS = F_LAMS, F_KL_BUDGETS, F_CALL_MARKS
SAMP = []               # (λ, tên, seed) của các mẫu đã lưu

if QUICK:
    G_PL, G_V = 160, 200
    F_K, F_BLK, F_M, F_NCTX = 8, 4, 8, 2
    F_STEPS, F_EVERY = 4, 2
    F_NSUB, F_CHUNK = 4, 16
    G_EVAL_NP, G_EVAL_NP_FULL, F_EVAL_B = 6, 8, 16
    F_LL_REPS = 2
    F_CALL_MARKS = [16, 32]
    SEEDS, TEST_SEEDS = [0, 1, 2], (2,)
    G_SCALE, G_CROSSCHECK = 1.0, True
    G_MIN_STEPS, G_TOTAL_HOURS = 2, 1.0
    D_CHUNK, D_M, D_NCTX = F_CHUNK, F_M, F_NCTX



# ------------------------------- DANH SÁCH JOB -------------------------------
#  JOBS: (phần, λ, tên, ưu tiên, spec, seeds).  kind: self | wdce | ppo | dtm | sdpo | dmpo | ref.
#  TÊN cấu hình giữ ĐÚNG như file protein/DNA -> cùng tên = CÙNG công thức, chỉ khác bài.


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
    #  src='ref': x_0 ~ p_ref (như dữ liệu offline của mã gốc). rep=4 mức che/mẫu (mã gốc 1) - bản MẠNH HƠN.
    return dict(_B3, kind="sdpo", src="ref", rep=4, **kw)     # beta = L·λ -> đích = π* của ta


def _dmpo(**kw):
    return dict(_B3, kind="dmpo", rep=4, **dict(dict(cstr=1.0), **kw))   # alpha = λ (rep=4 như mã gốc)

F_SPEC = {
    "REF:pretrained": dict(kind="ref", model="pre", sampler="block"),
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

SPECS = dict(G=F_SPEC)
JOBS = []



def _add(part, lam, names, prio, seeds=None):
    for n in names:
        JOBS.append((part, lam, n, prio, SPECS[part][n], seeds))


#  SÁU họ, 3 cấu hình/họ (giữ nguyên lưới của file protein/DNA).
FAM = dict(SELF=("SELF+E-R.0625:T25:R8:E2x", "SELF+E-R.125:T25:R8:E2x", "SELF+E-R.25:T25:R8:E2x"),
           PPO=("RKL-PPO:lr1e-5", "RKL-PPO:lr3e-5", "RKL-PPO"),
           WDCE=("WDCE:T25:R8:lr1e-5", "WDCE:T25:R8:lr3e-5", "WDCE:T25:R8"),
           DTM=("DTM:s.125:R8", "DTM:s.25:R8", "DTM:s.5:R8"),
           SDPO=("SDPO:R8:lr3e-5", "SDPO:R8", "SDPO:R8:lr3e-4"),
           DMPO=("DMPO:R8:c0", "DMPO:R8:c.5", "DMPO:R8:c1"))
GRID = {l: tuple(n for ns in FAM.values() for n in ns) for l in F_LAMS}
FROZEN_D = "SELF+E-R.125:T25:R8:E2x"      # cấu hình SELF thắng ở bài DNA (p1) - báo cáo riêng, KHÔNG quyết định
REF_D = FROZEN_D
S2_CFG = ['S2:a.0533:lr6.4e-5:b4:e.0606:t.5585:n5', 'S2:a.089:lr1.1e-4:b4:e.0443:t.6596:n2', 'S2:a.2476:lr3.7e-5:b16:e.0969:t.1249:n8', 'S2:a.2179:lr2.2e-4:b16:e.3955:t.2058:n7', 'S2:a.2814:lr3.1e-5:b2:e.0324:t.1057:n5', 'S2:a.0469:lr2.7e-4:b32:e.0379:t.339:n3', 'S2:a.0689:lr1.6e-4:b8:e.2893:t.0895:n11', 'S2:a.1687:lr3.8e-4:b2:e.2475:t.0543:n3', 'S2:a.1917:lr1.9e-4:b16:e.0709:t.287:n2', 'S2:a.0783:lr5.3e-5:b16:e.0518:t.0642:n3', 'S2:a.1011:lr9.1e-5:b4:e.0829:t.1742:n4', 'S2:a.0413:lr2.2e-5:b8:e.1548:t.4004:n10', 'S2:a.1306:lr3.2e-4:b16:e.1133:t.9202:n8', 'S2:a.1484:lr7.6e-5:b4:e.1324:t.243:n6', 'S2:a.1149:lr1.3e-4:b4:e.181:t.7791:n3', 'S2:a.0363:lr4.5e-5:b32:e.4624:t.4729:n9', 'S2:a.032:lr2.6e-5:b8:e.3383:t.0758:n6', 'S2:a.0606:lr4.6e-4:b8:e.2117:t.1475:n4']
GRID = {l: tuple(S2_CFG) for l in F_LAMS}


_BASE_FAMS = ("PPO", "WDCE", "DTM", "SDPO", "DMPO")
for _l in F_LAMS:
    _add("G", _l, ["REF:pretrained"], 1, seeds=[0])
    _add("G", _l, list(S2_CFG)[:G_NCFG], 1, seeds=[0])
    if PLAN == "s2+base":
        _add("G", _l, [n for f in _BASE_FAMS for n in FAM[f]], 2, seeds=[0])
if QUICK:       # QUICK: mỗi loại job một lần, để kiểm tra toàn bộ đường mã
    _KQ = ["REF:pretrained", S2_CFG[0], S2_CFG[1], "DTM:s.5:R8", "SDPO:R8", "DMPO:R8:c1", "WDCE:T25:R8", "RKL-PPO"]
    JOBS = [("G", F_LAMS[0], _n, 1, F_SPEC[_n], [0]) for _n in _KQ]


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
DEVICES = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device(_ACC)]
PRINT_LOCK, SEED_LOCK, RES_LOCK, KL_LOCK = threading.Lock(), threading.Lock(), threading.Lock(), threading.Lock()
RESULTS, EST, T_START, KEYLOCKS = [], {}, [time.time()], {}
torch.backends.cudnn.benchmark = True


def log(*a):
    s = " ".join(str(x) for x in a)
    with PRINT_LOCK:
        print(s, flush=True)
        with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
            f.write(s + "\n")


# ------------------------------- CHẨN ĐOÁN LỖI -------------------------------
STATUS = {}                                  # id luồng -> job đang chạy: label, t0, step, steps, t_step
FAILS, WARNS, SKIPS = [], [], []             # cho TÓM TẮT LỖI cuối log
RUNSTAT = dict(total=0, ok=0)
_NAN_OK = ("eps0", "wstep", "gnorm", "gnorm_late", "hfrac", "cv", "cstr", "essB_late", "neg_all", "dtm_wmax")   # cột được phép NaN theo thiết kế (gnorm: mọi bước bị bỏ -> có đếm riêng)
_FH = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
faulthandler.enable(file=_FH, all_threads=True)  # segfault / abort CUDA: ngăn xếp mọi luồng vẫn vào log.txt


def _warn(message, category, filename, lineno, file=None, line=None):
    log(f"[cảnh báo Python] {category.__name__}: {message} ({os.path.basename(filename)}:{lineno})")


def _thread_exc(a):
    log(f"LỖI không bắt được trong luồng {a.thread.name if a.thread else '?'}:\n"
        + "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))


warnings.showwarning = _warn
threading.excepthook = _thread_exc


def _mem(dev=None):
    """Bộ nhớ GPU (đang dùng / đỉnh từ lần đặt lại / trống), RAM, đĩa - không bao giờ ném lỗi."""
    out = []
    for d in ([dev] if dev is not None else DEVICES):
        try:
            if d.type == "cuda":
                fr, to = torch.cuda.mem_get_info(d)
                out.append(f"{d}: dùng {torch.cuda.memory_allocated(d) / 2 ** 30:.2f} GB, đỉnh "
                           f"{torch.cuda.max_memory_allocated(d) / 2 ** 30:.2f} GB, trống {fr / 2 ** 30:.1f}/{to / 2 ** 30:.1f} GB")
            elif d.type == "mps":
                out.append(f"{d}: dùng {torch.mps.current_allocated_memory() / 2 ** 30:.2f} GB, driver "
                           f"{torch.mps.driver_allocated_memory() / 2 ** 30:.2f} GB")
        except Exception as e:
            out.append(f"{d}: không đọc được bộ nhớ ({e})")
    try:
        mi = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in open("/proc/meminfo"))}
        out.append(f"RAM trống {mi['MemAvailable'] / 2 ** 20:.1f}/{mi['MemTotal'] / 2 ** 20:.1f} GB")
    except Exception:
        try:
            out.append(f"RAM máy {_RAM:.0f} GB")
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
        raise FloatingPointError(f"{bad[0]} bước cập nhật có loss/gradient NaN/Inf (> {limit}) - dừng job; "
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
        m = f"{label}: NaN/Inf trong kết quả - " + "; ".join(f"{k} ở bước {v[:6]}" for k, v in bad.items())
        log("  CẢNH BÁO " + m)
        WARNS.append(m)
    nb = max([r.get("n_nonfinite", 0) for r in rows] or [0])
    if nb:
        WARNS.append(f"{label}: đã bỏ {nb} bước cập nhật NaN/Inf (xem dòng [NaN/Inf])")
    na, ns = max([r.get("amp_skips", 0) for r in rows] or [0]), max([r.get("n_updates", 0) for r in rows] or [0])
    if ns and na > 0.05 * ns:
        WARNS.append(f"{label}: fp16 tràn số ở {na}/{ns} bước cập nhật (> 5%) - cân nhắc F_AMP = False")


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
    elif dev.type == "mps":
        torch.mps.synchronize()


def keylock(key):
    with KL_LOCK:
        return KEYLOCKS.setdefault(key, threading.Lock())


def _fork(dev, seed):
    """Ngữ cảnh RNG cố định (đánh giá dùng cùng nhiễu cho mọi phương pháp)."""
    class _F:
        def __enter__(self):
            self.cm = torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else [])
            self.cm.__enter__()
            self.ms = torch.mps.get_rng_state() if dev.type == "mps" else None
            (torch.cuda.manual_seed if dev.type == "cuda" else torch.manual_seed)(seed)

        def __exit__(self, *a):
            r = self.cm.__exit__(*a)
            if self.ms is not None:
                torch.mps.set_rng_state(self.ms)
            return r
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
        s.ms = 4096.0 if (getattr(net, "amp", False) and not s.ps[0].is_cuda) else None   # fp16 ngoài CUDA: hệ số nhân loss tự chỉnh
        s.good = 0
        s.loss_ok, s.overflow, s.n_overflow = True, False, 0

    def zero(s):
        s.opt.zero_grad()
        s.loss_ok = True

    def backward(s, loss):
        s.loss_ok = s.loss_ok and bool(torch.isfinite(loss.detach()))
        (s.sc.scale(loss) if s.sc is not None else loss * s.ms if s.ms is not None else loss).backward()

    def step(s):
        if s.sc is not None:
            s.sc.unscale_(s.opt)
        elif s.ms is not None:
            for p in s.ps:
                if p.grad is not None:
                    p.grad.div_(s.ms)
        g = float(torch.nn.utils.clip_grad_norm_(s.ps, s.clip if s.clip else float("inf")))
        s.overflow = (s.sc is not None or s.ms is not None) and s.loss_ok and not math.isfinite(g)
        s.n_overflow += int(s.overflow)
        if s.sc is not None:
            s.sc.step(s.opt)                         # tự bỏ bước nếu gradient có Inf/NaN
            s.sc.update()
        elif math.isfinite(g):
            s.opt.step()
            if s.ms is not None:
                s.good += 1
                if s.good >= 200:
                    s.ms, s.good = min(s.ms * 2, 65536.0), 0
        if not math.isfinite(g):
            s.opt.zero_grad()
            if s.ms is not None:
                s.ms, s.good = max(s.ms / 2, 1.0), 0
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
       mix='path': q(τ) = (1−ε)π_θ̄(τ) + ε π_old(τ) - mỗi đường rút thành phần một lần; điều kiện từng bước của q là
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
       WDCE) - cùng đích p_α ∝ π_θ̄^{1−α}π_β^α; nhãn đường giữ J, số hạng ELBO mang độ phủ. elbo_m: lấy lại elbo_m·M
       mẫu/ngữ cảnh (giảm nhiễu số hạng ELBO, không tốn thêm lần gọi reward). mix: xem sample_q. Mạng có cờ amp (D):
       forward/backward theo khúc D_CHUNK trạng thái (cộng dồn gradient - cùng loss)."""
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
    it0, _rs = _ck_resume(pi, op)                       # chạy tiếp ở phiên sau (chỉ lưu/nạp, không đổi công thức)
    if _rs is not None:
        ess, essK, essB, negs, gn, bad, BUF, b_cur = (_rs[k_] for k_ in ("ess", "essK", "essB", "negs", "gn", "bad", "BUF", "b_cur"))
    if cb and it0 == 0:
        cb(0, pi)
    for it in range(it0, steps):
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
            BUF.append(dict(cx=cx, a=a, X=Tr["X"], P=Tr["P"], V=Tr["V"], Mc=LM.exp().to(MC_DTYPE), qv=qv, lw=lw, lrK=lrK,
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
        _ck_tick(it + 1, steps, pi, op, dict(ess=ess, essK=essK, essB=essB, negs=negs, gn=gn, bad=bad, BUF=BUF, b_cur=b_cur))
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
       π_θ̄ = ảnh chụp lúc sinh lô - WDCE-R.x). Replay: giữ `buf` lô; tự chuẩn hoá theo ngữ cảnh trên CẢ bộ đệm; mỗi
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


# ---- (P1) BA BASELINE ĐỐI THỦ GẦN NHẤT - cài theo mã nguồn chính thức của từng paper -------------------------------
#  Mọi chi tiết KHÁC mã gốc đều được ghi ở đây (vì bài/thang reward khác) - paper sẽ ghi lại đúng danh sách này.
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
#  dùng bản D3 ngay từ đầu - đây là sửa lỗi cài đặt, KHÔNG phải làm yếu baseline.
def proj_dtm(pi_old, Qfn, ctx_sampler, lam, stats, steps, cb=None, every=10 ** 9, init=None, nctx=D_NCTX, M=D_M,
             epochs=4, cv=1.0, n_sub=None, clip=1.0, lr=None, buf=1, step=0.25, **kw):
    """DTM - Discrete Tilt Matching (Chen, Wang, Potaptchik, Kim, Albergo; ICML'26): ĐỐI THỦ GẦN NHẤT của SELF-TM.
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
            BUF.append(dict(cx=cx, X=Tr["X"], P=Tr["P"], V=Tr["V"], Mc=Tr["LT"].exp().to(MC_DTYPE), qv=qv))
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
    """SDPO - Discrete Diffusion Trajectory Alignment via Stepwise Decomposition (Han, Wang, Xu, Chu, Dang, Ye, Chen,
       Yue, Ermon; mã: github.com/hanjq17/discrete-diffusion-sdpo, SDPO_dna/sdpo_gosai.py::training_step).
       Mỗi bước: chọn t ngẫu nhiên, che x_0 theo q(x_t|x_0), tính 'reward ẩn' g_θ = β·(log p̂_θ − log p̂_ref)/L rồi
       loss = KL( softmax(r) ‖ softmax(g_θ) ) trên nhóm N mẫu cùng ngữ cảnh. Điểm cực tiểu: p_θ ∝ p_ref·e^{r/β}.
       KHÁC mã gốc (ghi rõ trong paper): (1) β của mã gốc tính TRÊN MỖI TOKEN (chia L = số vị trí: xem
       _compute_loss_t -> token_nll = batch_nll/count), nên điểm cực tiểu là p_θ ∝ p_ref·e^{L·r/β}. Để đích ĐÚNG BẰNG
       π* ∝ π_pre·e^{r/λ} của ta thì β = L·λ. (Ghi chú cho paper: β = 0.5 mặc định của mã gốc ứng với λ hiệu dụng
       = β/L = 0.0025 - tilt cực mạnh, gần như chỉ tối đa reward; điều này khớp việc SDPO báo Pred-Activity 6.30 cao
       hơn DRAKES 5.61. Vì vậy so ở CÙNG λ là bắt buộc, không thể so với số đã công bố.)
       (2) Mã gốc huấn luyện OFFLINE trên ~700k chuỗi Gosai CÓ nhãn thật (x_0 ~ p_ref) + 2 vòng gán nhãn lại 10k mẫu.
       Ở đây KHÔNG ai được dùng 700k nhãn thật (ngân sách reward hộp đen 96k như mọi phương pháp), nên src='ref':
       mỗi bước lấy 128 mẫu MỚI từ p_ref rồi gán nhãn - đúng tinh thần 'dữ liệu offline rút từ p_ref' của mã gốc.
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
    """DMPO - Distribution Matching Policy Optimization (Zhu, Guo, Choi, Molodyk, Yuan, Tao, Chen; ICML'26 Spotlight;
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



# ====== G: GSM8K - lời giải toán bằng mô hình ngôn ngữ masked diffusion (Qwen3-0.6B, dLLM A2D-MDLM) ==================
#  π_old = Qwen3-0.6B A2D-MDLM (dLLM): Qwen3 với attention HAI CHIỀU (chỉ che token đệm), không dịch logit, token che
#  <|mask|>. Khung sinh: [prompt đệm trái][F_K vị trí trả lời]. Mọi F_K vị trí trả lời đều là vị trí thật (kể cả EOS đệm,
#  mô hình được huấn luyện để điền EOS vào đuôi), nên KHÔNG có vị trí đệm trong vùng sinh.
#  reward = 1 nếu đáp số đúng (ưu tiên \boxed{}, rồi ####, rồi số cuối cùng), 0 nếu sai. HỘP ĐEN.
#  Mô hình được viết lại thuần torch (không phụ thuộc mã tuỳ biến của hub) để gắn LoRA và cắt đầu ra về V'.
G_MASKTOK, G_EOS, G_PAD = "<|mask|>", 151645, 151643
#  Kiến trúc Qwen3 + LoRA -> models/qwen3_mdlm.py; reward đáp số -> oracle.py; tải GSM8K + từ vựng V' -> dataloader_gsm8k.py.


def _amp_ok(dev):
    return dev.type in ("cuda", "mps") or (G_TEST_FP16 and dev.type == "cpu")


class GPolicy(nn.Module):
    """Giao diện net(c, x) -> logits [B, F_K, A] mà LÕI cần. c = chỉ số bài (trong băng prompt); x = trạng thái [B,F_K] với
       A = token che. Trọng số gốc (QBase) CHIA SẺ giữa mọi bản sao; chỉ LoRA là của từng bản. lora=None (π_old): bỏ qua
       nhánh LoRA. copy.deepcopy(π_old) cho bản có LoRA mới (B=0 -> cùng hàm với π_old); deepcopy bản có LoRA nhân đôi LoRA."""

    def __init__(s, P, lora=None):
        super().__init__()
        s._P = [P]                     # trong list để KHÔNG đăng ký làm module con (không vào .parameters()/state_dict)
        s.lora = lora
        s.K, s.A, s.blk, s.amp = F_K, P.A, F_BLK, bool(P.amp)

    def __deepcopy__(s, memo):
        P = s._P[0]
        lo = LoRA(P.dims, P.base.nl, G_LORA_R, P.dev)
        if s.lora is not None:
            lo.load_state_dict(s.lora.state_dict())
        new = GPolicy(P, lo)
        new.amp = s.amp
        new.train(s.training)
        return new

    def forward(s, c, x):
        P = s._P[0]
        B = x.shape[0]
        Lp = int(P.plen[c].max())
        ids = torch.cat([P.pid[c][:, G_PL - Lp:], P.base.vmap[x]], 1)
        valid = torch.cat([P.pmask[c][:, G_PL - Lp:], torch.ones(B, s.K, dtype=torch.bool, device=x.device)], 1)
        ck = bool(torch.is_grad_enabled() and s.lora is not None)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(s.amp and x.is_cuda)):
            h = P.base.hidden(ids, valid, s.lora, ck)
            h = _rms(h[:, Lp:], P.base.norm, P.base.eps)
            lg = F.linear(h, P.base.head_w)
        return lg.float()


# ------------------------------- dữ liệu, tokenizer, từ vựng thu gọn ---------------------------------------------
class _StubTok:
    """Tokenizer giả cho QUICK (mức byte + 4 token đặc biệt): không cần mạng."""
    def __init__(s):
        s.sp = {"<|im_start|>": 256, "<|im_end|>": 257, "<|endoftext|>": 258, "<|mask|>": 259}
        s.vocab_size = 260

    def apply_chat_template(s, msgs, add_generation_prompt=True, tokenize=False, **kw):
        return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    def encode(s, text):
        out, i = [], 0
        while i < len(text):
            for k, v in s.sp.items():
                if text.startswith(k, i):
                    out.append(v); i += len(k); break
            else:
                out.extend(text[i].encode("utf-8")); i += 1
        return out

    def __call__(s, text, add_special_tokens=False):
        return {"input_ids": s.encode(text)}

    def convert_tokens_to_ids(s, t):
        return s.sp.get(t)

    def decode(s, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode("utf-8", "ignore")

    def batch_decode(s, seqs, skip_special_tokens=True):
        return [s.decode(x) for x in seqs]


def _g_data():
    if QUICK:
        rs = np.random.RandomState(0)
        mk = lambda n: [(f"What is {a} plus {b}?", f"{a}+{b}={a + b}.\nThe answer is \\boxed{{{a + b}}}.", float(a + b))
                        for a, b in rs.randint(1, 50, (n, 2))]
        return mk(64), mk(24)
    return dl.load_gsm8k(DATA_DIR)


_GC = {}


def g_prepare():
    """Một lần mỗi tiến trình: dữ liệu, tokenizer, trọng số (CPU), từ vựng V', băng prompt. Lưu vào _GC."""
    if _GC:
        return
    t0 = time.time()
    train, test = _g_data()
    if QUICK:
        tok, cfg = _StubTok(), dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                    num_key_value_heads=2, head_dim=16, rope_theta=1e6, rms_norm_eps=1e-6, vocab_size=260)
        mask_id, eos, pad = 259, 257, 258
        g = torch.Generator().manual_seed(0)
        d, hd, nh, nk, ff, nl = 64, 16, 4, 2, 128, 2
        sd = {"model.embed_tokens.weight": torch.randn(260, d, generator=g) * 0.5,
              "model.norm.weight": torch.ones(d)}
        for i in range(nl):
            p = f"model.layers.{i}."
            for key, shp in (("self_attn.q_proj", (nh * hd, d)), ("self_attn.k_proj", (nk * hd, d)),
                             ("self_attn.v_proj", (nk * hd, d)), ("self_attn.o_proj", (d, nh * hd)),
                             ("mlp.gate_proj", (ff, d)), ("mlp.up_proj", (ff, d)), ("mlp.down_proj", (d, ff))):
                sd[p + key + ".weight"] = torch.randn(*shp, generator=g) * 0.1
            for key, n in (("input_layernorm", d), ("post_attention_layernorm", d), ("self_attn.q_norm", hd),
                           ("self_attn.k_norm", hd)):
                sd[p + key + ".weight"] = 1.0 + 0.1 * torch.randn(n, generator=g)
        mdir = None
    else:
        try:
            import transformers, huggingface_hub, safetensors
        except ImportError as e:
            raise RuntimeError(f"thiếu thư viện ({e}). Chạy: pip install -U transformers huggingface_hub safetensors")
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        mdir = snapshot_download(G_MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "tokenizer*"])
        cfg = json.load(open(os.path.join(mdir, "config.json"), encoding="utf-8"))
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(mdir)
        except Exception:
            from transformers import PreTrainedTokenizerFast
            tok = PreTrainedTokenizerFast.from_pretrained(mdir)
        if not getattr(tok, "chat_template", None):
            # transformers mới lưu khuôn chat ở chat_template.jinja; bản transformers cũ không tự đọc file này
            jp = os.path.join(mdir, "chat_template.jinja")
            if os.path.exists(jp):
                tok.chat_template = open(jp, encoding="utf-8").read()
                log("[GSM8K] khuôn chat nạp từ chat_template.jinja")
        sd = {}
        for fn in sorted(glob.glob(os.path.join(mdir, "*.safetensors"))):
            sd.update(load_file(fn))
        mask_id = tok.convert_tokens_to_ids(G_MASKTOK)
        if mask_id is None or mask_id < 0 or mask_id == getattr(tok, "unk_token_id", -2):
            mask_id = 151669
        eos, pad = G_EOS, G_PAD
    extra = sorted(int(i) for i in getattr(tok, "added_tokens_decoder", {}) if int(i) != mask_id
                   and int(i) < int(cfg["vocab_size"]))
    vfull = g_build_vocab(tok, train, eos, pad, G_V, extra)
    A = len(vfull)
    f2r = {int(v): i for i, v in enumerate(vfull)}
    # prompt: khuôn chat của chính mô hình, đệm TRÁI tới G_PL (RoPE tương đối -> dịch vị trí đồng đều không đổi kết quả)
    use_tpl = bool(getattr(tok, "chat_template", None))
    if not use_tpl:
        log("[GSM8K] CẢNH BÁO: tokenizer không có khuôn chat -> dùng khuôn ChatML của Qwen3 viết tay")
        WARNS.append("không có chat_template: dùng khuôn ChatML viết tay")

    def enc(q):
        msg = q + "\n" + G_INSTR
        if use_tpl:
            txt = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False)
        else:
            txt = f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"
        return tok(txt, add_special_tokens=False)["input_ids"]
    log("[GSM8K] prompt mẫu sau khuôn chat: " + repr(tok.decode(enc("What is 2+3?"), skip_special_tokens=False)[-300:]))
    allrows = [("train", r) for r in train] + [("test", r) for r in test]
    P_ids, P_len, gold, split, keepi = [], [], [], [], []
    drop = collections.Counter()
    for sp, (q, sol, g) in allrows:
        ids = enc(q)
        if len(ids) > G_PL:
            drop[sp] += 1
            continue
        P_ids.append(ids); P_len.append(len(ids)); gold.append(g); split.append(sp)
    N = len(P_ids)
    pid = torch.full((N, G_PL), pad, dtype=torch.long)
    pm = torch.zeros(N, G_PL, dtype=torch.bool)
    for i, ids in enumerate(P_ids):
        pid[i, G_PL - len(ids):] = torch.tensor(ids)
        pm[i, G_PL - len(ids):] = True
    rs = np.random.RandomState(0)
    te = [i for i, s_ in enumerate(split) if s_ == "test"]
    te = [te[j] for j in rs.permutation(len(te))]
    tr = [i for i, s_ in enumerate(split) if s_ == "train"]
    _GC.update(tok=tok, cfg=cfg, sd=sd, mask_id=mask_id, eos=eos, pad=pad, vfull=vfull, A=A, pid=pid, pmask=pm,
               plen=torch.tensor(P_len), gold=torch.tensor(gold, dtype=torch.float64), idx=dict(train=tr, test=te),
               drop=dict(drop), mdir=mdir, f2r=f2r)
    log(f"[GSM8K] dữ liệu + trọng số + V' sẵn sàng sau {time.time() - t0:.0f}s | train {len(tr)}, test {len(te)} "
        f"(bỏ vì prompt > {G_PL} token: {dict(drop) or 0}) | prompt TB {np.mean(P_len):.0f}, tối đa {max(P_len)} token | "
        f"V' = {A} token | mask id {mask_id}")


class GProblem:
    """π_old (Qwen3-0.6B A2D-MDLM, V' thu gọn), băng prompt, reward đáp số, trên MỘT thiết bị."""

    def __init__(s, dev):
        g = _GC
        s.dev, s.A, s.tok, s.eos, s.pad = dev, g["A"], g["tok"], g["eos"], g["pad"]
        s.amp = bool(F_AMP and _amp_ok(dev))
        s.pid, s.pmask, s.plen = g["pid"].to(dev), g["pmask"].to(dev), g["plen"].to(dev)
        s.gold = g["gold"]
        s.idx = {k: torch.tensor(v, dtype=torch.long, device=dev) for k, v in g["idx"].items()}
        c = g["cfg"]
        s.base = QBase(c, g["vfull"], g["mask_id"], G_PL + F_K + 8)
        s.base.load(g["sd"], g["vfull"])
        s.base = s.base.to(dev)
        s.dims = {n: (s.base.layers[0].lin[n].in_features, s.base.layers[0].lin[n].out_features) for n in G_T}
        s.set_amp(s.amp)
        s.pi_old = GPolicy(s).to(dev).eval()
        s.ev0 = {}                     # g-2: kết quả đánh giá π_old theo (seed, n, full)
        s.pi_old.requires_grad_(False)
        s.vfull = torch.as_tensor(g["vfull"], dtype=torch.long)
        s.stats = dict(n_train=len(g["idx"]["train"]), n_test=len(g["idx"]["test"]), A=s.A,
                       Lp_mean=float(g["plen"].float().mean()), Lp_max=int(g["plen"].max()))

    def set_amp(s, flag):
        """fp16 (trọng số gốc + autocast) hoặc fp32."""
        flag = bool(flag and _amp_ok(s.dev))
        s.base.cast(torch.float16 if flag else torch.float32)
        s.amp = flag
        s.ev0 = {}                     # đổi độ chính xác -> bỏ kết quả đánh giá đã lưu
        if hasattr(s, "pi_old"):
            s.pi_old.amp = flag

    def texts(s, a):
        ids = s.vfull[a.cpu()].tolist()
        out = []
        for r in ids:
            cut = len(r)
            for j, t in enumerate(r):
                if t == s.eos or t == s.pad:
                    cut = j
                    break
            out.append(r[:cut])
        return s.tok.batch_decode(out, skip_special_tokens=True), [len(r) for r in out]

    @torch.no_grad()
    def score(s, c, a, detail=False):
        """reward hộp đen: 1 nếu đáp số đúng. detail=True trả thêm (strict, độ dài sau khi cắt EOS)."""
        txt, ln = s.texts(a)
        gold = s.gold[c.cpu()].tolist()
        ok, st = zip(*[g_correct(t, g) for t, g in zip(txt, gold)])
        r = torch.tensor(ok, dtype=torch.float32, device=a.device)
        if detail:
            return r, torch.tensor(st, dtype=torch.float32, device=a.device), torch.tensor(ln, dtype=torch.float32,
                                                                                         device=a.device)
        return r


G_PROB = {}


def get_prob(dev):
    with keylock(("gsm", str(dev))):
        if str(dev) not in G_PROB:
            t0 = time.time()
            G_PROB[str(dev)] = GProblem(dev)
            log(f"[GSM8K] nạp Qwen3-0.6B + LoRA lên {dev} trong {time.time() - t0:.0f}s")
    return G_PROB[str(dev)]


def g_crosscheck(P):
    """So logit của ta với transformers.Qwen3 (mặt nạ hai chiều, 4D) cùng trọng số, trên vài prompt thật. KHÔNG dùng mã
       tuỳ biến của hub. Chỉ cảnh báo, không dừng. Độ lệch fp32 nên ≲ 1e-3; fp16 xem ở kiểm AMP."""
    if not G_CROSSCHECK:
        return
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        g, c = _GC, _GC["cfg"]
        keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "head_dim", "rope_theta", "rms_norm_eps", "vocab_size")
        hc = Qwen3Config(**{k: c[k] for k in keys}, tie_word_embeddings=True, attention_bias=False,
                         max_position_embeddings=4096, use_cache=False)
        hm = Qwen3ForCausalLM(hc)
        sd = {(k if k.startswith(("model.", "lm_head")) else "model." + k): v for k, v in g["sd"].items()}
        hm.load_state_dict(sd, strict=False)
        hm.tie_weights()
        hm = hm.to(P.dev).float().eval()
        was = P.amp
        P.set_amp(False)
        torch.manual_seed(0)
        cc = P.idx["test"][:3]
        x = torch.where(torch.rand(3, F_K, device=P.dev) < 0.7, torch.full((3, F_K), P.A, device=P.dev),
                        torch.randint(0, P.A, (3, F_K), device=P.dev))
        with torch.no_grad():
            ours = P.pi_old(cc, x)
            Lp = int(P.plen[cc].max())
            ids = torch.cat([P.pid[cc][:, G_PL - Lp:], P.base.vmap[x]], 1)
            val = torch.cat([P.pmask[cc][:, G_PL - Lp:], torch.ones(3, F_K, dtype=torch.bool, device=P.dev)], 1)
            m4 = (val[:, None, None, :] & val[:, None, :, None]) | torch.eye(ids.shape[1], dtype=torch.bool,
                                                                            device=P.dev)[None, None]
            ref = hm(input_ids=ids, attention_mask=m4).logits[:, Lp:][..., torch.as_tensor(g["vfull"], device=P.dev)]
        d = float((F.log_softmax(ours, -1) - F.log_softmax(ref.float(), -1)).abs().max())
        log(f"[KIỂM PIPELINE] log-prob của ta vs transformers.Qwen3 (hai chiều, fp32, trên V'): lệch tối đa {d:.2e} -> "
            + ("KHỚP" if d < 2e-3 else "KHÔNG KHỚP: xem lại QLayer"))
        if d >= 2e-3:
            WARNS.append(f"KIỂM PIPELINE: lệch {d:.2e} so với transformers.Qwen3")
        del hm
        P.set_amp(was)
        gc.collect()
        if P.dev.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        log("[KIỂM PIPELINE] không so được với transformers.Qwen3 (bỏ qua):\n" + traceback.format_exc())
        WARNS.append("KIỂM PIPELINE: không so được với transformers.Qwen3")


@torch.no_grad()
def g_coverage(P):
    """Khối lượng xác suất của π_old (toàn từ vựng) nằm trong V', trên trạng thái toàn-che của vài prompt TEST."""
    try:
        cc = P.idx["test"][:8]
        x = torch.full((8, F_K), P.A, device=P.dev)
        Lp = int(P.plen[cc].max())
        ids = torch.cat([P.pid[cc][:, G_PL - Lp:], P.base.vmap[x]], 1)
        val = torch.cat([P.pmask[cc][:, G_PL - Lp:], torch.ones(8, F_K, dtype=torch.bool, device=P.dev)], 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(P.amp and P.dev.type == "cuda")):
            h = _rms(P.base.hidden(ids, val, None, False)[:, Lp:], P.base.norm, P.base.eps)
            full = F.linear(h, P.base.emb.weight).float()
        inv = torch.as_tensor(_GC["vfull"], device=P.dev)
        pr = F.softmax(full, -1)
        mid = int(P.base.vmap[-1])
        pm = pr[..., mid].clone()                       # xác suất dồn vào chính token che: sampler không bao giờ sinh nó -> loại khỏi mẫu số
        pr[..., mid] = 0
        m = pr[..., inv].sum(-1) / pr.sum(-1).clamp_min(1e-12)
        mp = m.mean(0)
        log(f"[GSM8K] xác suất π_old đặt vào token che <|mask|> (bị loại, như mọi sampler MDLM): TB {float(pm.mean()):.3f},"
            f" lớn nhất {float(pm.max()):.3f}")
        log(f"[GSM8K] khối lượng của π_old (ngoài token che) nằm trong V' ở trạng thái toàn-che: TB {float(m.mean()):.3f}, "
            f"nhỏ nhất {float(m.min()):.3f} (V' = {P.A} token; π_old' = π_old chia lại trên V') | theo vị trí (TB 8 bài):"
            f" đầu {[round(float(v), 2) for v in mp[:4]]}, giữa {float(mp[F_K // 2]):.2f}, cuối {float(mp[-1]):.2f}")
        b, j = divmod(int(m.argmin()), F_K)
        q = pr[b, j] / pr[b, j].sum().clamp_min(1e-12)
        q[inv] = 0
        top = q.topk(5)
        log("  vị trí tệ nhất (bài %d, vị trí %d): token NGOÀI V' nhận nhiều xác suất nhất: " % (b, j)
            + ", ".join(f"{_GC['tok'].decode([int(t)])!r}({int(t)}) {float(v):.2f}" for v, t in zip(top.values, top.indices)))
        if float(m.mean()) < 0.9:
            WARNS.append(f"V' chỉ chứa {float(m.mean()):.2f} khối lượng của π_old (tăng G_V)")
    except Exception:
        log("[GSM8K] không đo được độ phủ của V':\n" + traceback.format_exc())


def g_amp_check(P):
    """Kiểm fp16 một lần trên GPU (sinh + 1 bước GradScaler + so log-xác suất fp16 với fp32 trên V').
       Lỗi hoặc lệch > 0.1 nats -> TẮT AMP (fp32, chậm hơn nhưng an toàn)."""
    global F_AMP
    if not (F_AMP and _amp_ok(P.dev)):
        return
    try:
        c = P.idx["train"][:4].repeat_interleave(4)
        pi = copy.deepcopy(P.pi_old)
        a, lw, lrK, _ = sample_q(pi, P.pi_old, c, DEF_EPS, keep=True, mix="path")
        op = _Opt(pi, F_LR)
        g, nst = float("nan"), 0
        for nst in range(1, 13):               # GradScaler bắt đầu ở 65536: vài bước đầu tràn là BÌNH THƯỜNG, nó tự hạ
            op.zero()
            op.backward(elbo_nll(pi, c, a).mean())
            g = op.step()
            if math.isfinite(g):
                break
        x0 = a.masked_fill(torch.rand(a.shape, device=P.dev) < 0.5, P.A)
        with torch.no_grad():
            l16 = F.log_softmax(P.pi_old(c, x0), -1)
            P.set_amp(False)
            l32 = F.log_softmax(P.pi_old(c, x0), -1)
            P.set_amp(True)
        mk = x0 == P.A
        d = (l16 - l32).abs()[mk]
        p32 = l32.exp()[mk]
        err = float(d.max())
        err_p = float(d[p32 > 1e-3].max())     # chỉ token có xác suất > 0.1% (token hiếm lệch lớn cũng không ảnh hưởng)
        kl = float((p32 * (l32[mk] - l16[mk])).sum(-1).mean())
        ok = bool(torch.isfinite(lw).all() and torch.isfinite(lrK).all() and math.isfinite(g)) and err_p < 0.1 and kl < 1e-2
        log(f"[GSM8K] kiểm AMP fp16: lệch log-prob so với fp32: tối đa {err:.1e} (mọi token), {err_p:.1e} (token p > 0.1%),"
            f" KL(fp32‖fp16) TB {kl:.1e} | chuẩn grad {g:.3g} sau {nst} bước GradScaler -> " + ("DÙNG fp16" if ok else "TẮT fp16"))
        if not ok:
            raise RuntimeError("AMP không đạt")
    except Exception:
        log("[GSM8K] AMP lỗi -> chạy fp32:\n" + traceback.format_exc())
        F_AMP = False
        for Pp in G_PROB.values():
            Pp.set_amp(False)


@torch.no_grad()
def g_app_ll(net, c, a, reps=None):
    """App-Log-Lik: ELBO any-order của chuỗi a dưới net, TB trên `reps` mức che ngẫu nhiên (nats/chuỗi)."""
    reps = reps or F_LL_REPS
    tot = torch.zeros(a.shape[0], device=a.device)
    for _ in range(reps):
        mp, mc = elbo_mask(a, net.K)
        tot += elbo_lp(net, c, a, mp, mc)
    return tot / reps


@torch.no_grad()
def eval_G(net, P, lam, seed, full, n=None):
    """Mỗi bài TEST (cố định, cùng thứ tự mọi acc) sinh 1 lời giải. reward = tỉ lệ đúng (mục tiêu huấn luyện, hộp đen);
       fmt = tỉ lệ có \\boxed/#### (đúng định dạng); len = số token trước EOS; uniq = tỉ lệ lời giải khác nhau;
       KL_path = KL(π_θ‖π_old) trên đường F_K/F_BLK bước (chính xác theo kỳ vọng); J_low = reward − λ·KL_path;
       app_ll = median ELBO any-order dưới π_old của các lời giải sinh ra (chỉ ở bước 0 và cuối)."""
    n = n or (G_EVAL_NP_FULL if full else G_EVAL_NP)
    ca = P.idx["test"][:n]
    base = net is P.pi_old or (net.lora is not None and all(not bool(b.any()) for b in net.lora.B))
    key = (seed, n, bool(full))
    fp = os.path.join(OUT, "cache", f"ev0_s{seed}_n{n}_{int(bool(full))}_{'fp16' if P.amp else 'fp32'}.pt")
    if base and key not in P.ev0 and os.path.exists(fp):          # đánh giá π_old đã có từ phiên trước
        try:
            dd, xx = torch.load(fp, map_location=P.dev, weights_only=False)
            P.ev0[key] = (dd, xx)
        except Exception:
            pass
    if base and key in P.ev0:                   # g-2: π_old (hoặc LoRA B = 0, cùng hàm từng bit) -> dùng lại
        d, x = P.ev0[key]
        d = dict(d, J_low=d["reward"] - lam * d["KL_path"])
        return d, x.clone()
    if base:
        net = P.pi_old
    with _fork(P.dev, 777 + seed):
        xs, kls = [], []
        for i in range(0, ca.shape[0], F_EVAL_B):
            x, kl = sample_kl(net, P.pi_old, ca[i:i + F_EVAL_B])
            xs.append(x); kls.append(kl)
        x, kl = torch.cat(xs), torch.cat(kls)
        ll = torch.cat([g_app_ll(P.pi_old, ca[i:i + F_EVAL_B], x[i:i + F_EVAL_B])
                        for i in range(0, ca.shape[0], F_EVAL_B)]) if full else None
    r, st, ln = P.score(ca, x, detail=True)
    d = dict(reward=float(r.mean()), fmt=float(st.mean()), len=float(ln.mean()),
             uniq=float(torch.unique(x.cpu(), dim=0).shape[0] / x.shape[0]), n_eval=int(x.shape[0]),
             KL_path=float(kl.mean()), J_low=float(r.mean() - lam * kl.mean()))
    if ll is not None:
        d["app_ll"] = float(ll.median())
    if base:
        P.ev0[key] = (dict(d), x.clone())
        try:
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            torch.save((dict(d), x.cpu()), fp)
        except Exception:
            pass
    return d, x


def _safe_name(s):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s)




# ---------------------------- ASHA: dung som cau hinh te (s2) ----------------------------
#  SHA (Karnin+ 2013; Jamieson & Talwalkar 2016) / ASHA (Li+ 2020, MLSys). Dung duoc NGUYEN VEN
#  vi file da danh gia san moi EVERY buoc -> rung co san, KHONG can checkpoint.
#  Ban BAT DONG BO: moi job so diem cua no voi cac job DA ghi diem o cung rung + cung lam;
#  chua du SHA_ETA diem thi cho di tiep (dung luat ASHA). Chi ap cho kind="self".
#  Diem xep hang = reward (co o MOI moc eval). Chon cau hinh CUOI CUNG lam ngoai bang
#  results.jsonl theo SO COT THANG SDPO - khong nhet nguong cua ho vao day cho do sinh loi.
SHA_ON = True
SHA_RUNGS = (188, 376)
SHA_ETA = 2
_SHA_LOCK = threading.Lock()
_SHA_PATH = os.path.join(OUT, "sha.json")


class _ShaStop(Exception):
    """Tin hieu dung som - bat trong ham chay job, KHONG de lan ra run_jobs (khong phai loi)."""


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



G_RUN = dict(scale=1.0)          # hệ số số lô, do main() đặt (xem G_SCALE ở đầu file)


def _save_samples(x, lam, name, seed, P):
    try:
        os.makedirs(os.path.join(OUT, "samples"), exist_ok=True)
        base = os.path.join(OUT, "samples", f"G_l{lam}_{_safe_name(name)}_s{seed}")
        np.save(base + ".npy", x.to(torch.int16).cpu().numpy())
        ca = P.idx["test"][:x.shape[0]]
        txt, _ = P.texts(x[:8])
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump([dict(gold=float(P.gold[int(c)]), text=t) for c, t in zip(ca[:8].tolist(), txt)], f,
                      ensure_ascii=False, indent=1)
        SAMP.append((lam, name, seed))
    except Exception:
        log("Không lưu được mẫu:\n" + traceback.format_exc())


# ---------------------- LƯU GIỮA JOB / CHẠY TIẾP Ở PHIÊN SAU ------------------------------------------------------
#  Job SELF dài hơn một phiên: cứ G_CKPT_MIN phút, và ngay trước khi phiên hết MAX_HOURS, lưu TOÀN BỘ trạng thái vòng lặp
#  (LoRA, Adam + GradScaler, replay buffer, các danh sách thống kê, RNG CPU/CUDA/numpy, số lần gọi reward, các dòng đánh
#  giá đã có) vào OUT/ckpt/<job>.pt. Phiên sau chạy lại ĐÚNG lệnh cũ: job nạp trạng thái và đi tiếp từ lô đã dừng.
#  Chỉ là lưu/nạp: công thức và thứ tự tính không đổi (RNG khôi phục nên dãy ngẫu nhiên nối tiếp như chạy liền).
class _Pause(Exception):
    """Phiên sắp hết giờ: trạng thái job đã lưu, job sẽ chạy tiếp ở phiên sau."""


_CKT = threading.local()


def _ck_path(lam, name, seed):
    return os.path.join(OUT, "ckpt", f"G_l{lam}_{_safe_name(name)}_s{seed}.pt")


def _rng_get(dev):
    st = dict(cpu=torch.get_rng_state(), np=np.random.get_state())
    if dev.type == "cuda":
        st["cuda"] = torch.cuda.get_rng_state(dev)
    return st


def _rng_set(st, dev):
    torch.set_rng_state(st["cpu"])
    np.random.set_state(st["np"])
    if dev.type == "cuda" and "cuda" in st:
        torch.cuda.set_rng_state(st["cuda"], dev)


def _opt_state(op):
    return dict(opt=op.opt.state_dict(), sc=None if op.sc is None else op.sc.state_dict(), ms=op.ms, good=op.good,
                n_overflow=op.n_overflow)


def _opt_load(op, st):
    op.opt.load_state_dict(st["opt"])
    if op.sc is not None and st["sc"] is not None:
        op.sc.load_state_dict(st["sc"])
    op.ms, op.good, op.n_overflow = st["ms"], st["good"], st["n_overflow"]


def _ck_resume(pi, op):
    """Gọi trong vòng huấn luyện, SAU khi tạo π và optimizer: (lô bắt đầu, biến cục bộ đã lưu hoặc None)."""
    c = getattr(_CKT, "ctx", None)
    if c is None or c.get("state") is None:
        return 0, None
    st = c.pop("state")
    pi.lora.load_state_dict(st["lora"])
    _opt_load(op, st["op"])
    _rng_set(st["rng"], c["dev"])
    c["t_prev"] = time.time()
    log(f"[TIẾP] {c['label']}: nạp trạng thái lô {st['it']}/{c['steps']} (đã gọi reward {c['Q'].calls} lần)")
    return st["it"], st["loc"]


def _ck_save(c, it, pi, op, loc):
    t0 = time.time()
    st = dict(it=it, lora={k: v.detach() for k, v in pi.lora.state_dict().items()}, op=_opt_state(op), loc=loc,
              rng=_rng_get(c["dev"]), calls=c["Q"].calls, rows=c["rows"], x=c["last"].get("x"),
              train_el=time.time() - c["clock"]["t0"], ev=c["clock"]["eval"], job_sec=c["job_sec0"] + time.time() - c["t_job"],
              steps=c["steps"], scale=G_RUN["scale"], ver=VER)
    os.makedirs(os.path.dirname(c["path"]), exist_ok=True)
    tmp = c["path"] + ".tmp"
    torch.save(st, tmp)
    os.replace(tmp, c["path"])
    c["t_save"] = time.time()
    log(f"[LƯU] {c['label']}: lô {it}/{c['steps']} -> {os.path.relpath(c['path'], OUT)} "
        f"({os.path.getsize(c['path']) / 2 ** 30:.2f} GB, {time.time() - t0:.0f}s)")


def _ck_tick(it, steps, pi, op, loc):
    """Gọi CUỐI mỗi lô: lưu định kỳ; nếu lô kế tiếp (và lần đánh giá kèm theo) không kịp trước khi phiên hết giờ thì lưu
       rồi dừng job (_Pause)."""
    c = getattr(_CKT, "ctx", None)
    if c is None or it >= steps:
        return
    now = time.time()
    dt = now - c["t_prev"]
    c["t_prev"] = now
    c["dt"] = max(c.get("dt", 0.0) * 0.7, dt)            # ước lượng (thận trọng) thời gian một lô
    nxt = c["dt"] * 1.25 + (c["t_ev"] if (it + 1) % c["every"] == 0 else 0.0) + (0.0 if QUICK else 120.0)
    end = now + nxt > T_START[0] + MAX_HOURS * 3600
    if end or now - c["t_save"] > G_CKPT_MIN * 60:
        _ck_save(c, it, pi, op, loc)
    if end:
        raise _Pause(it)


def run_G(dev, lam, name, spec, seed, with_ckpt=True):
    """Một cấu hình trên GSM8K. π_old = Qwen3-0.6B A2D-MDLM (V'); reward = đáp số đúng (hộp đen, 0/1); ngữ cảnh huấn
       luyện = F_NCTX bài TRAIN lấy ngẫu nhiên KHÔNG lặp mỗi lô, F_M lời giải/bài; đánh giá LUÔN trên bài TEST (không
       bao giờ huấn luyện trên chúng). Số lô = round(F_STEPS × hệ số của KẾ HOẠCH), every giữ ~8 lần đánh giá/job.
       Job SELF có lưu giữa chừng và chạy tiếp ở phiên sau (xem _ck_tick)."""
    P = get_prob(dev)
    t0 = time.time()
    scale = G_RUN["scale"]
    if spec["kind"] == "ref":
        d, x = eval_G(P.pi_old, P, lam, seed, True)
        d.update(part="G", ver=VER, method=name, lam=lam, seed=seed, step=0, round=0, calls=0,
                 train_time=time.time() - t0, job_min=(time.time() - t0) / 60, sampler="block", g_scale=scale,
                 **spec_tags(spec))
        if with_ckpt:
            _save_samples(x, lam, name, seed, P)
        return [d]
    sc = lambda v: max(1, int(round(v * scale)))
    steps = sc(spec["steps"])
    every = max(1, int(round(steps * spec["every"] / spec["steps"]))) if with_ckpt else 10 ** 9   # giữ ~8 lần đánh giá/job
    rungs = {int(r // 94) * every for r in SHA_RUNGS}          # 94 = F_EVERY gốc: rung = 2·every và 4·every (188, 376 ở hệ số 1)
    Qtrue = CountQ(lambda c, a: P.score(c, a))
    seed_all(seed, dev)
    ntr = P.idx["train"].shape[0]
    ctx_sampler = lambda k: P.idx["train"][torch.randperm(ntr, device=dev)[:k]]
    rows, clock, last = [], dict(t0=time.time(), eval=0.0), {}
    path, state, job_sec0 = _ck_path(lam, name, seed), None, 0.0
    if with_ckpt and RESUME and os.path.exists(path):
        try:
            state = torch.load(path, map_location=dev, weights_only=False)
            if state.get("steps") != steps or state.get("ver") != VER:
                log(f"[TIẾP] bỏ checkpoint {os.path.basename(path)}: khác kế hoạch (steps {state.get('steps')} ≠ {steps})")
                state = None
        except Exception:
            log(f"[TIẾP] không đọc được {path} (bỏ qua, chạy lại từ đầu):\n" + traceback.format_exc())
            state = None
    if state is not None:
        rows[:] = state["rows"]
        Qtrue.calls = state["calls"]
        clock["t0"], clock["eval"] = time.time() - state["train_el"], state["ev"]
        job_sec0 = state["job_sec"]
        if state.get("x") is not None:
            last["x"] = state["x"]
    if with_ckpt and spec["kind"] == "self":
        _CKT.ctx = dict(path=path, state=state, dev=dev, rows=rows, Q=Qtrue, clock=clock, last=last, steps=steps,
                        every=every, t_ev=G_RUN.get("t_ev") or 0.0, t_prev=time.time(), t_save=time.time(),
                        t_job=time.time(), job_sec0=job_sec0, label=f"{name} λ={lam} s{seed}")

    def cb(step, pi, **extra):
        te = time.time()
        d, x = eval_G(pi, P, lam, seed, full=(step == 0 or step == steps))
        clock["eval"] += time.time() - te
        d.update(extra)
        d.update(part="G", ver=VER, method=name, lam=lam, seed=seed, step=step, round=0, calls=Qtrue.calls,
                 train_time=time.time() - clock["t0"] - clock["eval"], sampler="block", g_scale=scale,
                 **spec_tags(spec))
        rows.append(d)
        last["x"] = x
        if (SHA_ON and spec["kind"] == "self" and step in rungs and step < steps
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
    finally:
        _CKT.ctx = None
    if pi is not None and with_ckpt and (not rows or rows[-1]["step"] != steps):
        cb(steps, pi)
    for row in rows:
        row.update({k: v for k, v in stats.items() if k not in row})
        row["job_min"] = (job_sec0 + time.time() - t0) / 60
        row["sha_stop"] = _sha_at
    if with_ckpt and pi is not None:
        _save_samples(last["x"], lam, name, seed, P)
        if seed == SEEDS[0]:
            try:
                os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
                torch.save({k: v.detach().half().cpu() for k, v in pi.lora.state_dict().items()},
                           os.path.join(OUT, "models", f"G_l{lam}_{_safe_name(name)}_s{seed}.pt"))
            except Exception:
                log("Không lưu được LoRA:\n" + traceback.format_exc())
    if os.path.exists(path):
        try:
            os.remove(path)                    # job xong (hoặc ASHA dừng): checkpoint không còn cần
        except OSError:
            pass
    return rows


# ---------------------- đo tốc độ và chọn hệ số số lô (G_SCALE = None) ------------------------------------------
def _job_est(spec, scale, t_it, t_ev):
    """Giây GPU ước lượng của một job ở hệ số `scale`: phần huấn luyện tỉ lệ EST_MIN so với SELF + các lần đánh giá."""
    if spec["kind"] == "ref":
        return 2.0 * t_ev
    return EST_MIN[spec["kind"]] / EST_MIN["self"] * t_it * F_STEPS * scale + (7.0 + 2.0 * G_EVAL_NP_FULL / G_EVAL_NP) * t_ev


def g_probe(P):
    """Đo tốc độ trên thiết bị này: 1 lô SELF (cấu hình giữa lưới, n_sub = F_NSUB) và 1 lần đánh giá giữa chừng.
       Chạy KHỞI ĐỘNG trước (không tính giờ) để bỏ chi phí lần đầu của CUDA. Trên CUDA đo ĐÚNG cỡ lô thật
       (F_NCTX × F_M mẫu, F_EVAL_B bài/lô đánh giá): lô nhỏ không lấp đầy GPU nên nhân lên sẽ ước lượng quá cao.
       Trên CPU/MPS đo lô thu nhỏ 1 × 8 rồi nhân lên (ở đó chi phí gần tuyến tính theo số mẫu)."""
    spec = _self(**_F, wmode="geo", step=0.125, **_E2)
    Qc = CountQ(lambda c, a: P.score(c, a))
    ntr = P.idx["train"].shape[0]
    cs = lambda k: P.idx["train"][torch.randperm(ntr, device=P.dev)[:k]]
    seed_all(12345, P.dev)
    run_kind(dict(spec, steps=1, nctx=1, M=8), P.pi_old, Qc, cs, F_LAMS[0], {}, 1, None, 10 ** 9, P.pi_old)
    eval_G(P.pi_old, P, F_LAMS[0], 98, False, n=8)
    full = P.dev.type == "cuda"
    nc, m = (F_NCTX, F_M) if full else (1, 8)
    ne = min(G_EVAL_NP, F_EVAL_B) if full else 8
    _sync(P.dev)
    t0 = time.time()
    run_kind(dict(spec, steps=1, nctx=nc, M=m), P.pi_old, Qc, cs, F_LAMS[0], {}, 1, None, 10 ** 9, P.pi_old)
    _sync(P.dev)
    t_it = (time.time() - t0) * F_NCTX * F_M / (nc * m)
    t0 = time.time()
    eval_G(P.pi_old, P, F_LAMS[0], 99, False, n=ne)
    _sync(P.dev)
    t_ev = (time.time() - t0) * G_EVAL_NP / ne
    return t_it, t_ev


def _fit_scale(specs, t_it, t_ev, avail, nd):
    """Hệ số số lô lớn nhất để `specs` vừa `avail` giây trên `nd` thiết bị (âm = phần đánh giá đã vượt ngân sách)."""
    if not specs:
        return float("inf")
    per1 = [_job_est(sp, 1.0, t_it, t_ev) for sp in specs]
    ev = [_job_est(sp, 0.0, t_it, t_ev) for sp in specs]
    tr = [a - b for a, b in zip(per1, ev)]
    s_all = (avail * nd - sum(ev)) / max(sum(tr), 1e-9)
    s_one = (avail - max(ev)) / max(max(tr), 1e-9)
    return min(s_all, s_one)


def _plan_specs(k, base, ref):
    return ref + base + [F_SPEC[S2_CFG[0]]] * (k * len(F_LAMS))


def g_plan(P, jobs):
    """KẾ HOẠCH cho cả thí nghiệm (nhiều phiên): số cấu hình S2 (k) và số lô/job. Lập MỘT lần (đo tốc độ) rồi ghi
       OUT/plan.json; các phiên sau dùng lại y nguyên để mọi job cùng ngân sách. Trả (k, hệ số, t_it, t_ev).
       Tự động: k lớn nhất (≤ G_NCFG) sao cho TỔNG giờ (G_TOTAL_HOURS, cộng mọi phiên) cho mỗi job ≥ G_MIN_STEPS lô."""
    pth = os.path.join(OUT, "plan.json")
    if RESUME and not G_REPLAN and os.path.exists(pth):
        pl = json.load(open(pth, encoding="utf-8"))
        log(f"[KẾ HOẠCH] dùng lại {pth}: {pl['k']} cấu hình S2 × {len(F_LAMS)} λ, {pl['steps']} lô/job (hệ số "
            f"{pl['scale']:.4f}), đo lúc lập: 1 lô SELF {pl['t_it']:.0f}s, 1 lần đánh giá {pl['t_ev']:.0f}s")
        return pl["k"], pl["scale"], pl["t_it"], pl["t_ev"]
    kmax = len(S2_CFG) if G_NCFG is None else max(1, min(G_NCFG, len(S2_CFG)))
    t_it, t_ev = g_probe(P)
    nd = len(DEVICES)
    specs = [kw["spec"] for _, kw in jobs]
    ref = [sp for sp in specs if sp["kind"] == "ref"]
    base = [sp for sp in specs if sp["kind"] not in ("ref", "self")]
    avail = G_TOTAL_HOURS * 3600 * 0.9
    if G_SCALE is not None:
        k, steps = kmax, max(1, int(round(F_STEPS * float(G_SCALE))))
    else:
        tab, k, steps = [], None, None
        for kk in range(kmax, 0, -1):
            st = int(F_STEPS * min(1.0, max(0.0, _fit_scale(_plan_specs(kk, base, ref), t_it, t_ev, avail, nd))))
            tab.append((kk, st))
            if k is None and st >= G_MIN_STEPS:
                k, steps = kk, st
        if k is None:
            k, steps = 1, G_MIN_STEPS
        log("[KẾ HOẠCH] số lô/job theo số cấu hình S2 với tổng G_TOTAL_HOURS = %g giờ: " % G_TOTAL_HOURS
            + ", ".join(f"k={kk}: {st}" for kk, st in sorted(tab)[:10]))
    scale = steps / F_STEPS
    tot = sum(_job_est(sp, scale, t_it, t_ev) for sp in _plan_specs(k, base, ref)) / nd / 3600
    pl = dict(k=k, steps=steps, scale=scale, t_it=t_it, t_ev=t_ev, total_h=tot, made=time.strftime("%Y-%m-%d %H:%M"),
              cfgs=list(S2_CFG[:k]))
    json.dump(pl, open(pth, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log(f"[KẾ HOẠCH] đo trên {P.dev}: 1 lô SELF = {t_it:.0f}s, 1 lần đánh giá ({G_EVAL_NP} bài) = {t_ev:.0f}s -> CHỌN {k} "
        f"cấu hình S2 × {len(F_LAMS)} λ, {steps} lô/job (gốc {F_STEPS}). Tổng ~{tot:.1f} giờ = ~{math.ceil(tot / MAX_HOURS)}"
        f" phiên × {MAX_HOURS:g} giờ. Đã ghi {pth} (xoá file này hoặc đặt G_REPLAN = True để lập lại).")
    if tot > G_TOTAL_HOURS * 1.05:
        WARNS.append(f"kế hoạch cần ~{tot:.0f} giờ > G_TOTAL_HOURS = {G_TOTAL_HOURS:g} (đã giữ tối thiểu {G_MIN_STEPS} lô/job)")
    return k, scale, t_it, t_ev


# ------------------------------- TỔNG HỢP ------------------------------------------------------------------------
def _calib_g(dl, cur, lam, order):
    """Mỗi cấu hình huấn luyện: KL đã đi, reward, J, ESS, ổn định, thời gian (TB seed); J_best = J_low tốt nhất trên các
       điểm kiểm tra; REF = mốc (mô hình gốc)."""
    import pandas as pd
    tr = [m for m in order if not m.startswith("REF")]
    rows = {}
    cols = ["KL_path", "reward", "fmt", "J_low", "ESS_late", "essK_all", "essB_late", "n_nonfinite", "amp_skips", "job_min",
            "sha_stop"]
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
    g = dl[dl.method == "REF:pretrained"]
    if len(g):
        rows["REF:pretrained"] = {c: float(g[c].mean()) for c in ("KL_path", "reward", "fmt", "J_low") if c in g}
    if rows:
        _show(f"----- HIỆU CHỈNH (λ={lam}): J_best = J_low tốt nhất trên các điểm kiểm tra; job_min = phút/job thật;"
              f" sha_stop = bước ASHA dừng (0 = chạy hết) -----", pd.DataFrame(rows).T, nd=3)


def summarize_G(d):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(d):
        return
    log("\n############ GSM8K (bài TEST; π_old = Qwen3-0.6B A2D-MDLM, từ vựng thu gọn V') ############")
    log("reward = tỉ lệ đáp số ĐÚNG (mục tiêu huấn luyện, hộp đen, TB trên bài TEST cố định) | fmt = tỉ lệ có \\boxed/####"
        " | len = số token trước EOS | uniq = tỉ lệ lời giải khác nhau | app_ll = median ELBO any-order dưới π_old |"
        f" KL_path = KL(π_θ‖π_old) trên đường {F_K // F_BLK} bước (chính xác theo kỳ vọng) | J_low = reward − λ·KL_path (CAO"
        " = tốt; MỤC TIÊU THẬT).")
    log("REF:pretrained = mô hình gốc qua sampler của ta (zero-shot, khuôn chat, F_K token). Model card của dLLM báo ~29.8%"
        " ở giao thức khác (gsm8k_cot 5-shot, 256 token), nên chỉ để tham khảo, không phải mốc khớp.")
    sc = sorted(set(float(x) for x in d["g_scale"].dropna())) if "g_scale" in d else [1.0]
    log(f"Hệ số số lô g_scale trong dữ liệu: {sc} (1.0 = thiết lập gốc).")
    fin = d.sort_values("step").groupby(["lam", "method", "seed"]).tail(1)
    cols = [c for c in ["reward", "fmt", "len", "uniq", "app_ll", "KL_path", "J_low", "calls", "ESS_late", "essK_all",
                        "essB_late", "neg_all", "gnorm_late", "alpha_late", "n_nonfinite", "amp_skips", "job_min",
                        "sha_stop"] if c in fin]
    allt = []
    for lam in sorted(set(fin.lam)):
        order = _order(fin[fin.lam == lam], "G", lam)
        dl = fin[(fin.lam == lam) & fin.method.isin(order)]
        if not len(dl):
            continue
        log(f"\n===== GSM8K λ={lam} (β cuối = {1 / lam:.0f}) =====")
        t = dl.groupby("method")[cols].mean().reindex(order)
        t.insert(t.columns.get_loc("J_low") + 1, "J_low_sd", dl.groupby("method").J_low.std().reindex(order))
        t["n_seed"] = dl.groupby("method").size().reindex(order)
        _show("----- Điểm cuối (TB seed) -----", t, nd=3)
        allt.append(t.assign(lam=lam))
        tr = [m for m in order if not m.startswith("REF")]
        cur = d[(d.lam == lam) & d.method.isin(tr)]
        _calib_g(dl, cur, lam, order)
        mets = [("J_low", 0), ("reward", 0), ("fmt", 0), ("KL_path", 1)]
        if REF_D in tr:
            _show(f"----- So cặp theo seed với {REF_D}: 'k/n (Δ TB)' = số seed TỐT HƠN (KL_path: thấp hơn; còn"
                  f" lại: cao hơn) -----", _winpivot(dl[dl.method.isin(tr)], mets, REF_D, tr))
        for met in ("J_low", "reward", "KL_path"):
            if met in cur and cur[met].notna().any():
                _show(f"----- {met} tại CÙNG số lần gọi reward thật -----", _at_calls(cur, tr, met, F_CALL_MARKS), nd=3)
        fr = {}
        for m in tr:
            vals = []
            for kb in F_KL_BUDGETS:
                v = [g[g.KL_path <= kb].reward.max() for _, g in cur[cur.method == m].groupby("seed")]
                v = [x for x in v if x == x]
                vals.append(np.mean(v) if v else np.nan)
            fr[m] = vals
        if fr:
            _show("----- BIÊN REWARD–KL: reward tốt nhất ở mọi điểm kiểm tra có KL_path ≤ ngân sách (TB seed) -----",
                  pd.DataFrame(fr, index=[f"KL≤{k}" for k in F_KL_BUDGETS]).T, nd=3)
    if allt:
        pd.concat(allt).to_csv(os.path.join(OUT, "table_G_final.csv"))
    try:
        lams = sorted(set(fin.lam))
        fig, axs = plt.subplots(2, len(lams), figsize=(8 * len(lams), 11), squeeze=False)
        cmap = plt.get_cmap("tab20")
        for j, lam in enumerate(lams):
            order = _order(fin[fin.lam == lam], "G", lam)
            tr = [m for m in order if not m.startswith("REF")]
            cur = d[(d.lam == lam) & d.method.isin(tr)]
            for i, m in enumerate(tr):
                g = cur[cur.method == m].groupby("step")[["calls", "reward", "KL_path", "J_low"]].mean()
                g = g.sort_values("calls")
                axs[0, j].plot(g.KL_path, g.reward, "o-", ms=3, lw=1, label=m, color=cmap(i % 20))
                axs[1, j].plot(g.calls, g.J_low, "-", lw=1.2, label=m, color=cmap(i % 20))
            ref = fin[(fin.lam == lam) & (fin.method == "REF:pretrained")]
            for m, g in ref.groupby("method"):
                axs[0, j].scatter(g.KL_path.mean(), g.reward.mean(), marker="*", s=120, color="k")
                axs[0, j].annotate(m, (g.KL_path.mean(), g.reward.mean()), fontsize=7)
            axs[0, j].set_xscale("symlog", linthresh=1.0)
            axs[0, j].set_xlabel("KL_path(π_θ‖π_old)"); axs[0, j].set_ylabel("reward (độ chính xác GSM8K)")
            axs[0, j].set_title(f"GSM8K λ={lam}: biên reward–KL (trên-trái = tốt)"); axs[0, j].legend(fontsize=5)
            axs[1, j].set_xlabel("số lần gọi reward"); axs[1, j].set_ylabel("J_low = reward − λ·KL, cao = tốt")
        fig.tight_layout()
        p = os.path.join(OUT, "partG.png")
        fig.savefig(p, dpi=100)
        log(f"Đã lưu {p}")
    except Exception as e:
        log("Lỗi vẽ G:\n" + traceback.format_exc())
        WARNS.append(f"vẽ hình G lỗi: {type(e).__name__}: {str(e)[:200]} (tại {_where(e)})")


def _decide_g(d):
    """Xếp hạng. Chọn cấu hình CUỐI CÙNG của S2 ngoài file này, theo luật của file s2 gốc (số cột thắng baseline mạnh nhất
       trên bảng results.jsonl): ở đây chỉ in số liệu cần cho luật đó, KHÔNG nhét ngưỡng vào code."""
    import pandas as pd
    if not len(d):
        return
    fin = d.sort_values("step").groupby(["lam", "method", "seed"]).tail(1)
    log("\n############ GSM8K - XẾP HẠNG THEO J_low (điểm cuối; ASHA dừng sớm tính ở bước dừng) ############")
    fam_of = {n: f for f, ns in FAM.items() for n in ns}
    for lam in sorted(set(fin.lam)):
        dl = fin[(fin.lam == lam) & ~fin.method.str.startswith("REF")]
        if not len(dl):
            continue
        cols = [c for c in ("J_low", "reward", "fmt", "KL_path", "ESS_late", "sha_stop", "job_min") if c in dl]
        t = dl.groupby("method")[cols].mean().sort_values("J_low", ascending=False)
        t.insert(0, "họ", ["S2" if m.startswith("S2:") else fam_of.get(m, "?") for m in t.index])
        _show(f"----- λ={lam}: mọi cấu hình, xếp theo J_low giảm dần -----", t, nd=3)
        ref = fin[(fin.lam == lam) & (fin.method == "REF:pretrained")]
        if len(ref):
            log(f"  mốc REF:pretrained: reward {float(ref.reward.mean()):.3f}, fmt {float(ref.fmt.mean()):.3f}")
        best = t.groupby("họ").head(1)
        _show(f"----- λ={lam}: cấu hình tốt nhất của MỖI họ (1 seed: chưa phải kiểm định thống kê) -----", best, nd=3)
        if "S2" in set(t["họ"]) and len(set(t["họ"])) > 1:
            s2 = float(best[best["họ"] == "S2"].J_low.iloc[0])
            oth = best[best["họ"] != "S2"]
            log("  S2 tốt nhất hơn họ khác ở J_low: " + ", ".join(f"{h} {s2 - float(r.J_low):+.3f}" for h, r in
                                                                   zip(oth["họ"], oth.itertuples())))
    log("\nLưu ý: file này chạy 1 seed (seed 0) cho các cấu hình S2, như file s2 gốc. Kết luận thắng/thua chỉ có nghĩa khi"
        " gộp thêm seed; luật chọn cấu hình cuối nằm ngoài file.")


def summarize():
    import pandas as pd
    df = pd.DataFrame(RESULTS)
    if df.empty:
        log("Không có kết quả."); return
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.max_rows", 300)
    df.to_csv(os.path.join(OUT, "results.csv"), index=False)
    dG = df[df.part == "G"]
    for fn in (summarize_G, _decide_g):
        try:
            fn(dG.copy())
        except Exception as e:
            log(f"Lỗi tổng hợp ({fn.__name__}):\n" + traceback.format_exc())
            WARNS.append(f"tổng hợp {fn.__name__} lỗi: {type(e).__name__}: {str(e)[:200]} (tại {_where(e)})")
    log(f"\nĐã lưu trong {OUT}: results.csv / results.jsonl, log.txt, table_G_final.csv, partG.png, samples/, models/,"
        f" cache/")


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



def _cell(p, m, bases, low):
    """Một ô bảng thắng/thua. p: bảng seed × phương pháp. '✓' = TB tốt hơn MỌI đối thủ có dữ liệu VÀ cách đối thủ mạnh hơn
       ≥ 1 sai số chuẩn của hiệu (GHÉP CẶP theo seed nếu ≥ 2 seed chung: sd(Δ)/√n - seed cố định bài/khởi tạo; nếu không:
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



# ------------------------------- CHẠY ----------------------------------------
RUNNERS = dict(G=run_G)


def save_row(r):
    with RES_LOCK:
        RESULTS.append(r)
        try:
            with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f:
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
            if kw["spec"]["kind"] == "self":       # job SELF tự lưu và dừng khi hết giờ: chỉ cần đủ ~2 lô
                need = min(need, 2.5 * G_RUN.get("t_it", 0.0) + 2 * (G_RUN.get("t_ev") or 0.0) + 600.0)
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
                keys = [k for k in ("calls", "reward", "fmt", "len", "uniq", "app_ll", "KL_path", "J_low",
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
            except _Pause as e:
                log(f"⏸ TẠM DỪNG {label} ở lô {e.args[0]} (đã lưu): phiên đã dùng {(time.time() - T_START[0]) / 3600:.2f}"
                    f" giờ. Chạy lại ĐÚNG lệnh này để chạy tiếp.")
                SKIPS.append(f"tạm dừng (chạy tiếp phiên sau): {label}")
                STATUS.pop(tid, None)
                return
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
    """Bài GSM8K là bài MỚI -> không có kết quả gói sẵn."""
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
    log(f"===== SELF-TM {VER} (GSM8K, Qwen3-0.6B masked diffusion LM) | thiết bị {DEVICES} | QUICK={QUICK} | PLAN={PLAN} |"
        f" torch {torch.__version__} | seeds {SEEDS} | SHARD {SHARD}/{NSHARD} =====")
    _env_info()
    threading.Thread(target=_heartbeat, args=(_HB_STOP,), daemon=True, name="heartbeat").start()
    if prev:
        vc = {}
        for r in prev:
            vc[r.get("ver")] = vc.get(r.get("ver"), 0) + 1
        log(f"NẠP KẾT QUẢ CŨ: {len(prev)} dòng {vc} ({len(done)} job đã xong, job cùng tên sẽ KHÔNG chạy lại).")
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
        log(f"SHARD = {SHARD}/{NSHARD}: acc này chạy {len(jobs)} job (tải mỗi acc, GPU-giờ theo EST_MIN gốc: "
            + ", ".join(f"{x / 60:.1f}" for x in load) + "). Bảng cuối log chỉ gồm phần của acc này: gửi"
            " log/results của CẢ các acc để phân tích gộp.")
    log(f"Còn {len(jobs)} job (ưu tiên 1 -> {MAX_PRIO}): " + "; ".join(lb for lb, _ in jobs[:12])
        + (" ..." if len(jobs) > 12 else ""))
    if jobs:
        t0 = time.time()
        STATUS[threading.get_ident()] = dict(label="chuẩn bị GSM8K + Qwen3-0.6B", t0=t0, t_step=t0)
        g_prepare()
        P = get_prob(DEVICES[0])
        g_crosscheck(P)
        g_coverage(P)
        g_amp_check(P)
        k, G_RUN["scale"], t_it, t_ev = g_plan(P, jobs)
        G_RUN["t_ev"], G_RUN["t_it"] = t_ev, t_it
        STATUS.pop(threading.get_ident(), None)
        keep = set(S2_CFG[:k])
        drop = [lb for lb, kw in jobs if kw["spec"]["kind"] == "self" and kw["name"] not in keep]
        jobs = [(lb, kw) for lb, kw in jobs if not (kw["spec"]["kind"] == "self" and kw["name"] not in keep)]
        if drop:
            log(f"[KẾ HOẠCH] chạy {k}/{len(S2_CFG)} cấu hình S2 đầu danh sách; bỏ {len(drop)} job S2 còn lại.")
        has = lambda kw: os.path.exists(_ck_path(kw["lam"], kw["name"], kw["seed"]))
        jobs.sort(key=lambda j: not has(j[1]))          # job đang dở (có checkpoint) chạy trước
        nck = sum(has(kw) for _, kw in jobs)
        if nck:
            log(f"[TIẾP] {nck} job đang dở sẽ chạy tiếp từ checkpoint.")
        st = P.stats
        log(f"[GSM8K] sẵn sàng sau {time.time() - t0:.0f}s | {st['n_train']} bài train / {st['n_test']} bài test | prompt TB "
            f"{st['Lp_mean']:.0f}, tối đa {st['Lp_max']} token | V' = {st['A']} | F_K={F_K}, F_BLK={F_BLK} -> "
            f"{F_K // F_BLK} bước/đường | {_mem()}")
        s = G_RUN["scale"]
        if t_it is not None:
            for p, l, n, pr, sp, seeds in JOBS:
                EST[(p, n)] = _job_est(sp, s, t_it, t_ev)
        tot = sum(EST[_job_key(kw)] for _, kw in jobs)
        if s < 1.0 and jobs:
            log("\n" + "!" * 100 + f"\n!!! SỐ LÔ/JOB = {max(1, round(F_STEPS * s))} (gốc {F_STEPS}),"
                f" every = {max(1, round(max(1, round(F_STEPS * s)) * F_EVERY / F_STEPS))} (gốc {F_EVERY}), rung ASHA theo cùng tỉ lệ.\n"
                "!!! MỌI tham số khác giữ nguyên. Đây là ngân sách NHỎ hơn ngân sách gốc (G_TOTAL_HOURS).\n" + "!" * 100)
        log(f"Còn lại: {len(jobs)} job, ~{tot / 3600 / len(DEVICES):.1f} giờ (chưa trừ phần job dở đã chạy) -> phiên này"
            f" chạy tối đa MAX_HOURS = {MAX_HOURS:g} giờ, phần còn lại chạy tiếp khi chạy lại ĐÚNG lệnh này.")
        if jobs:
            run_jobs(jobs)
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
