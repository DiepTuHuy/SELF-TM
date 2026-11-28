# SELF-TM — thiết kế enhancer DNA (benchmark DNA của DRAKES)

Mục tiêu: tối ưu hoạt tính enhancer ở dòng tế bào HepG2 cho chuỗi DNA dài 200 nt. π_old là CNN khử nhiễu MDLM
pretrained của DRAKES. Reward là oracle Enformer `ft` (hộp đen). Oracle `eval` (huấn luyện trên tập khác) và oracle
ATAC dùng để báo cáo: Pred-Activity, ATAC-Acc, tương quan 3-mer với top 0,1% HepG2, App-Log-Lik, KL_path, J_low.

| File | Nội dung |
|---|---|
| `finetune_selftm.py` | CONFIG, danh sách job, lõi thuật toán (SELF-TM + 5 họ baseline), đánh giá, ASHA, chạy, tổng hợp |
| `dataloader_gosai.py` | data pipeline: tải 7 file từ zip DRAKES, chuẩn hoá sang `drk_*.pt`, nạp |
| `models/dnaconv.py` | CNN khử nhiễu của DRAKES (thuần PyTorch) |
| `oracle.py` | oracle gReLU Enformer (thuần PyTorch) |
| `utils.py` | unpickler giới hạn để nạp checkpoint gốc, đọc file trên HTTP Range |
| `prior_results/` | kết quả các đợt D1 (144 dòng) và D2 (837 dòng). Trước đây nhúng dạng base64 trong file; job đã có kết quả sẽ không chạy lại |
| `results/` | kết quả đã gộp của D1 + D2 + đợt quét S2 (`results.csv` 1 401 dòng, `table_D_final.csv`, `table_P1_board_l0.2.csv`, `log.txt`) và `published_baselines.csv` (số công bố của DRAKES, SDPO, mô hình gốc, kèm nguồn) |
| `visualize_results.py` | vẽ kết quả trong `results/` → `figures/` (`dna_sosanh.png`, `dna_tatca.png`, `dna_selftm.png`) |
| `visualize_data.py` | đặc điểm dataset Gosai → `figures/dna_dulieu.png` (đọc `gosai_all.csv.gz`, vài giây) |
| `visualize_sample.py` | dự đoán trên một mẫu → `figures/dna_mau.png` (chạy mô hình gốc + DRAKES trên CPU, ~3 phút) |
| `env.sh` | cài thư viện |

## Data

```bash
python dataloader_gosai.py                 # đủ 7 file (~6 GB tải về, oracle gốc bị xoá sau khi chuẩn hoá)
python dataloader_gosai.py --skip-oracle   # bỏ 2 oracle Enformer ft/eval (2 × 2,76 GB)
```

| Khoá | File gốc (trong `data_and_model/`) | Bản gọn |
|---|---|---|
| `stats` | `mdlm/gosai_data/processed_data/gosai_all.csv.gz` (**có trong repo**) | `drk_stats.pt` |
| `cnn_pre`, `cnn_drakes`, `cnn_drakes0` | `mdlm/outputs_gosai/pretrained.ckpt`, `mdlm/reward_bp_results_final/{finetuned,zero_alpha}.ckpt` | `drk_cnn_*.pt` |
| `orc_ft`, `orc_eval` | `mdlm/outputs_gosai/lightning_logs/reward_oracle_{ft,eval}.ckpt` | `drk_orc_{ft,eval}.pt` |
| `orc_atac` | `mdlm/gosai_data/binary_atac_cell_lines.ckpt` | `drk_orc_atac.pt` |

Bản gọn chỉ chứa tensor, nạp lại bằng `torch.load(weights_only=True)`. Bản gọn nhỏ đặt trong `outputs/.../cache/`,
bản gọn của oracle đặt trong `data_and_model/selftm_processed/dna/`.

## Kết quả

```bash
python visualize_results.py                # đọc results/, ghi figures/*.png (vài giây, không cần GPU)
python visualize_data.py                   # hình đặc điểm dataset
python visualize_sample.py                 # hình dự đoán một mẫu (CPU đủ)
```

Các siêu tham số của SELF-TM (hình `*_selftm.png` cho thấy ảnh hưởng của từng cái):

| Tên | Trong mã | Ý nghĩa |
|---|---|---|
| λ | `lam` | độ cứng của sợi dây kéo mô hình về mô hình gốc (β = 1/λ): λ nhỏ thì mô hình được phép đi xa |
| α | `step` / `wstep` | bước tiến mỗi vòng về phía đích đã nghiêng theo reward: α = 1 là bước đầy đủ, nhỏ hơn là bước thận trọng |
| ε | `eps` | tỉ lệ trộn mô hình gốc vào phân phối lấy mẫu, q = (1 − ε)·π_θ + ε·π_old, để trọng số không bùng nổ |
| temper | `temper` | phần đầu của quá trình huấn luyện dùng để tăng dần độ phạt KL từ 0 lên 1/λ ("khởi động") |
| buf | `buf` | replay buffer: số lô gần nhất được dùng lại ở mỗi lần cập nhật |
| n_sub | `n_sub` | số bước khử nhiễu ngẫu nhiên được chọn trên mỗi đường sinh, ở mỗi epoch |
| lr | `lr` | tốc độ học (learning rate) |

**So sánh toàn bộ phương pháp** (biểu đồ cột, mỗi ô một thước đo như Bảng 1 của SDPO): 11 phương pháp trong bài báo (số công bố, 3 seed, lấy từ
`results/published_baselines.csv`), hai dòng SELF-TM, và RKL-PPO, WDCE mình chạy lại trong pipeline của mình (λ = 0,2, cấu hình chọn trên
seed 0–1, đo trên seed 2–4). JASPAR và Entropy chưa được SELF-TM tính nên để "—".

Hai dòng SELF-TM: **λ = 0,2** là cấu hình chốt trước, đo trên 3 seed mới (2–4); **λ = 0,05** là cấu hình tốt nhất của đợt quét S2, chọn và đo
trên cùng seed 0–1 (nên hơi lạc quan), đọc theo bộ lấy mẫu của DRAKES (`@mdlm`). λ = 0,05 được chọn vì ở đó mô hình lệch gốc xa gần bằng
DRAKES (KL_path 28,5 so với 30,8). Pipeline của mình đánh giá lại DRAKES ra 5,69 / 94,4% / 0,888 / −264, khớp số công bố.

**SELF-TM so với DRAKES và SDPO** (`dna_sosanh.png`): bốn thước đo mà SELF-TM đã tính, cột = số công bố của DRAKES, SDPO và hai dòng SELF-TM ở trên.

![dna_sosanh](figures/dna_sosanh.png)

**Toàn bộ phương pháp** (`dna_tatca.png`):

![dna_tatca](figures/dna_tatca.png)

**Ảnh hưởng của từng siêu tham số** (16 cấu hình của đợt quét S2 × 3 λ × 2 seed = 84 job). Mỗi siêu tham số chia các job thành nhóm
thấp / vừa / cao, mỗi cột là trung vị của nhóm; thang y dùng chung trên mỗi hàng nên so được giữa các siêu tham số. Đo tại **bước 188
(24 000 lần gọi reward, 1/4 ngân sách)** vì mọi job đều có điểm này; chỉ tính job chạy đủ ngân sách thì lệch, do ASHA dừng nhiều job ở nhóm
lr thấp và α cao. Đây là ảnh hưởng trung bình khi các siêu tham số khác thay đổi đồng thời (lưới Latin hypercube), không phải thí nghiệm
đổi từng cái một.

![dna_selftm](figures/dna_selftm.png)

Đợt quét S2 mới chạy trên seed 0–1 (chính là các seed dùng để chỉnh), chưa chạy trên seed mới 2–4; `log.txt` cũng ghi "chưa đủ dữ
liệu … kết luận khi gộp CẢ các acc".

## Chạy đợt quét s2 (10 account Kaggle, GPU T4 × 2, bật Internet)

```bash
python finetune_selftm.py --shard k        # account k = 0 … 9; thay cho selftm_s2d_file{k}.py
python finetune_selftm.py --merge --results-dir <thư mục chứa results*.jsonl của 10 account>   # thay GOP_selftm_s2d.py
```

- 20 cấu hình S2 (Latin hypercube log-uniform trên 6 núm: α 0,03–0,25; lr 2e-5–5e-4; buf 2–32; ε 0,03–0,5;
  temper 0,05–1,0; n_sub 2–16) × 3 λ {0,0125; 0,05; 0,2} × 2 seed = **120 job, 12 job/account**.
- Thời gian đo được 90,5 phút/job. Mỗi account mất tối đa 9,0 giờ (khi ASHA không dừng sớm job nào), kỳ vọng ~4,5 giờ.
- ASHA dừng sớm cấu hình kém ở bước 188 và 376 (giữ nửa trên mỗi lần, eta = 2); ngưỡng ghi ở `sha.json`
  trong thư mục kết quả. Nhờ đó chi phí kỳ vọng mỗi cấu hình là 0,50 job thay vì 1,00.
- Ngân sách khớp nhau ở mọi cấu hình: `steps = 750`, `every = 94`, `M = 128` -> 96k lần gọi reward mỗi job.

Kết quả ghi vào `outputs/hupo_results_s2d_s<k>/`: `log.txt`, `results.jsonl`, `results.csv`, `table_D_final.csv`,
`table_P1_board_*.csv`, `partD.png`, `samples/`, `models/`, `cache/`. Gửi `log.txt` + `results.jsonl` của cả 10
account rồi gộp bằng `--merge`.

## Đặc điểm dataset và dự đoán trên một mẫu

![dna_dulieu](figures/dna_dulieu.png)

Dữ liệu Gosai et al. (735 156 đoạn enhancer 200 nt, mỗi đoạn có hoạt tính ở HepG2, K562, SK-N-SH). Hoạt tính HepG2 lệch rất mạnh:
phần lớn gần 0, chỉ 0,1% trên 6,3. Nhóm top 0,1% là nhóm mà thước đo 3-mer so khớp; nhóm này nhiều GC hơn hẳn (G+C = 62% so với 46%) và giàu các 3-mer
chứa CG.

![dna_mau](figures/dna_mau.png)

Một mẫu = một chuỗi 200 nt. Hình dùng oracle **ATAC** (có sẵn trong repo) để dự đoán chuỗi có "mở" ở 7 dòng tế bào hay không; oracle HepG2 dùng làm
reward (2,76 GB) không đi kèm repo nên không dùng ở đây. Chuỗi thật là chuỗi có hoạt tính HepG2 cao nhất; chuỗi sinh ra là chuỗi số 0 của mô hình
gốc, DRAKES (seed 0, sinh lại bằng bộ lấy mẫu MDLM 128 bước) và SELF-TM (đọc từ `results/samples/D_l0.05_S2_a.1129_…_s0.npy`, 640 chuỗi cùng bộ lấy mẫu).
SELF-TM là cấu hình J_low cao nhất ở λ = 0,05 trên seed 0–1 (cùng cấu hình dòng "SELF-TM λ=0,05" của `dna_tatca.png`), seed 0. Các ô C, D dùng 32 chuỗi đầu của mỗi
mô hình (SELF-TM: 78% mở ở HepG2, 3-mer 0,84); trên cả 640 chuỗi SELF-TM có 83,6% mở ở HepG2 (đúng số trong `results.csv`), nên số 32 chuỗi nhiễu hơn.
Ở mẫu này SELF-TM không hơn DRAKES ở hai thước đo C, D (λ = 0,05 chỉ chọn để cùng mức lệch khỏi mô hình gốc, xem trên).
