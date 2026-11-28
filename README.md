# SELF-TM: Self-anchored Target Matching

Mã thực nghiệm của SELF-TM: tinh chỉnh mô hình khuếch tán rời rạc (masked diffusion) theo một reward **hộp đen**
(không dùng gradient của reward). SELF-TM được so với các baseline RKL-PPO, WDCE, DTM, SDPO và DMPO, cùng ngân sách
96k lần gọi reward cho mỗi job. Bố cục repo theo [DRAKES](https://github.com/ChenyuWang-Monica/DRAKES) (Wang et al., ICLR 2025).

```
.
├── selftm_dna/        # thiết kế enhancer DNA (HepG2) — benchmark DNA của DRAKES
├── selftm_protein/    # inverse folding protein (độ bền ddG) — benchmark protein của DRAKES
├── selftm_gsm8k/      # giải toán GSM8K bằng mô hình ngôn ngữ masked diffusion (Qwen3-0.6B)
└── data_and_model/    # dataset + trọng số, theo đúng bố cục BASE_PATH của DRAKES
```

Mỗi benchmark có cùng một bộ file:

| File | Vai trò |
|---|---|
| `finetune_selftm.py` | file chạy chính, **một file cố định cho mọi account** (chọn phần việc bằng `--shard k`, gộp bằng `--merge`) |
| `dataloader_*.py` | data pipeline: tải dữ liệu + trọng số, chuẩn hoá, nạp |
| `oracle.py` (protein: `protein_oracle/`) | reward hộp đen |
| `models/` (protein: `fmif/`) | kiến trúc mô hình gốc π_old, viết lại thuần PyTorch |
| `utils.py` | nạp checkpoint an toàn, đọc file qua HTTP Range |
| `env.sh` | cài thư viện |
| `outputs/` | kết quả chạy (`log.txt`, `results.jsonl`, bảng, hình) |
| `results/` | bản kết quả đã gộp của các đợt đã chạy (`results.csv`, bảng, `log.txt`), để vẽ lại hình mà không cần chạy lại |
| `visualize_results.py` | trực quan hoá kết quả trong `results/` → `figures/*.png` (mỗi benchmark 3 hình) |
| `visualize_data.py` | trực quan hoá đặc điểm dataset → `figures/*_dulieu.png` (mỗi benchmark 1 hình) |
| `visualize_sample.py` | (DNA, protein) dự đoán trên một mẫu → `figures/*_mau.png` |

## Data và trọng số

Dataset nằm sẵn trong `data_and_model/`. Trọng số mô hình thì không (xem `.gitignore`): `finetune_selftm.py`
tự tải khi chạy lần đầu, hoặc có thể tải trước bằng data pipeline.

| Benchmark | Dataset (có trong repo) | Trọng số (tự tải) | Nguồn |
|---|---|---|---|
| DNA | `mdlm/gosai_data/processed_data/gosai_all.csv.gz` — 735 156 chuỗi enhancer 200 nt (Gosai et al. 2023), 50 MB | CNN pretrained / DRAKES / DRAKES α=0 (80 MB), oracle Enformer ft + eval (2 × 2,76 GB), oracle ATAC (286 MB) | [zip dữ liệu DRAKES](https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip?rlkey=yf7w0pm64tlypwsewqc01wmfq&st=xe8dzn8k&dl=0) |
| Protein | `proteindpo_data/` — pickle ProteinDPO (339 train / 10 valid / 12 test) + 361 file PDB AlphaFold, 25 MB | FMIF pretrained / DRAKES / DRAKES α=0, 2 oracle ddG (74 MB) | zip dữ liệu DRAKES |
| GSM8K | `gsm8k/train.jsonl`, `gsm8k/test.jsonl` — 7 473 / 1 319 bài, 5 MB | Qwen3-0.6B A2D-MDLM (~1,2 GB, Hugging Face `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`) | [openai/grade-school-math](https://github.com/openai/grade-school-math) |

Data pipeline (chạy từ gốc repo; tải đúng các file cần từ zip 5,66 GB của DRAKES bằng HTTP Range, không tải cả zip):

```bash
python selftm_dna/dataloader_gosai.py                # thêm --skip-oracle để bỏ 2 oracle Enformer 2,76 GB
python selftm_protein/dataloader_proteindpo.py
python selftm_gsm8k/dataloader_gsm8k.py
```

Mặc định dữ liệu nằm ở `data_and_model/` (trên Kaggle: `/tmp/data_and_model`, để không tính vào output). Đổi bằng
`--data-dir`. Các bản đã chuẩn hoá (`drk_*.pt`, `f_bank.pt`) nằm ở `data_and_model/selftm_processed/`.

## Kết quả thực nghiệm

Số của DRAKES và SDPO lấy từ
bài báo của họ — [DRAKES (arXiv 2410.13643)](https://arxiv.org/abs/2410.13643), [SDPO (arXiv 2507.04832)](https://arxiv.org/abs/2507.04832),
mã SDPO: [hanjq17/discrete-diffusion-sdpo](https://github.com/hanjq17/discrete-diffusion-sdpo) (repo chỉ có mã, không kèm kết quả) —
và nằm trong `selftm_*/results/published_baselines.csv` kèm nguồn từng dòng. Số của SELF-TM nằm trong `selftm_*/results/results.csv`.
Vẽ lại bằng `python selftm_dna/visualize_results.py` và `python selftm_protein/visualize_results.py` (vài giây, không cần GPU).

Ba phương pháp dùng thông tin khác nhau, nên đọc kèm ghi chú trên hình: DRAKES truyền gradient qua reward; SDPO học offline từ dữ
liệu có nhãn; SELF-TM chỉ gọi reward như hộp đen, 96 000 lần.

Mỗi benchmark có 3 hình kết quả: **SELF-TM so với DRAKES và SDPO** (4 thước đo SELF-TM đã tính), **biểu đồ so sánh toàn bộ phương pháp** (11 phương pháp trong Bảng 1 / 2 của SDPO, kèm SELF-TM) và
**ảnh hưởng của từng siêu tham số của SELF-TM** (λ, α, ε, temper, buf, n_sub, lr). Thêm vào đó: **hình đặc điểm dataset** (cả ba benchmark)
và **hình dự đoán trên một mẫu** (DNA, protein). Hai hình thêm này vẽ bằng `visualize_data.py` và `visualize_sample.py` trong từng thư mục
benchmark (hình mẫu chạy mô hình trên CPU, vài phút).

**Hình dự đoán trên một mẫu** so *mô hình gốc*, *DRAKES* (checkpoint công bố, sinh lại trên CPU) và *SELF-TM*. Mẫu SELF-TM đọc từ file mẫu đã lưu
khi huấn luyện (`selftm_*/results/samples/*.npy`, lấy từ các thư mục `samples_mdlm/` và `samples_fm/` của output Kaggle `dna-dna`, `protein-protein`),
nên không cần trọng số hay GPU; mỗi file đã được chấm lại và khớp `results.csv`. Mẫu và cấu hình SELF-TM được chọn theo quy tắc ghi trước trong từng
file, không chọn mẫu đẹp. Cấu hình SELF-TM chỉ là một lần chạy (seed 0), không phải trung bình.

**DNA** — tinh chỉnh mô hình sinh DNA để enhancer hoạt động mạnh ở tế bào gan (HepG2):

![DNA: SELF-TM so với DRAKES và SDPO](selftm_dna/figures/dna_sosanh.png)

![DNA: toàn bộ phương pháp](selftm_dna/figures/dna_tatca.png)

![DNA: siêu tham số của SELF-TM](selftm_dna/figures/dna_selftm.png)

![DNA: đặc điểm dataset](selftm_dna/figures/dna_dulieu.png)

![DNA: dự đoán trên một mẫu](selftm_dna/figures/dna_mau.png)

**Protein** — thiết kế chuỗi acid amin cho khung xương 3D cho trước sao cho protein bền. SELF-TM mới chạy seed 0 (chưa có seed mới):

![Protein: SELF-TM so với DRAKES và SDPO](selftm_protein/figures/protein_sosanh.png)

![Protein: toàn bộ phương pháp](selftm_protein/figures/protein_tatca.png)

![Protein: siêu tham số của SELF-TM](selftm_protein/figures/protein_selftm.png)

![Protein: đặc điểm dataset](selftm_protein/figures/protein_dulieu.png)

![Protein: dự đoán trên một mẫu](selftm_protein/figures/protein_mau.png)

**GSM8K** — chỉ có hình đặc điểm dataset (không cần mô hình):

![GSM8K: đặc điểm dataset](selftm_gsm8k/figures/gsm8k_dulieu.png)

Chưa có hình kết quả hay dự đoán: SELF-TM chưa có kết quả GSM8K dùng được (các lần chạy thử cho reward 1–2% so với 6,5% của mô hình gốc), DRAKES không có benchmark ngôn ngữ, còn SDPO báo cáo GSM8K trên LLaDA-8B-Instruct
(78,6 → 81,2) chứ không phải Qwen3-0.6B, nên chưa so được.

## Chạy

```bash
bash selftm_dna/env.sh                          # một lần
python selftm_dna/finetune_selftm.py --shard 3  # account thứ 3 của đợt quét
python selftm_dna/finetune_selftm.py --merge --results-dir <thư mục chứa results*.jsonl của các account>
python selftm_dna/finetune_selftm.py -h         # mọi tham số
```

Trên Kaggle (GPU T4 × 2, bật Internet), mỗi account chạy một cell:

```
!git clone <URL repo này> selftm && python selftm/selftm_dna/finetune_selftm.py --shard 3
```

Kết quả ghi vào `/kaggle/working/hupo_results_<VER>_s<k>/` như trước. Chạy lại đúng lệnh cũ thì job đã xong được
bỏ qua (RESUME). Cách chia account và thời gian của từng benchmark có trong README của thư mục đó.

## Nguồn mã và dữ liệu

- DRAKES: Wang et al., *Fine-Tuning Discrete Diffusion Models via Reward Optimization with Applications to DNA and
  Protein Design*, ICLR 2025 — [mã](https://github.com/ChenyuWang-Monica/DRAKES), dữ liệu và trọng số pretrained.
- Dữ liệu enhancer: Gosai et al. 2023. ProteinMPNN: Dauparas et al. 2022. GSM8K: Cobbe et al. 2021.
