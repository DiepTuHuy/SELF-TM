# SELF-TM — inverse folding protein (benchmark protein của DRAKES)

Mục tiêu: thiết kế chuỗi acid amin từ xương sống (3D) sao cho protein bền về nhiệt động. π_old là ProteinMPNN-FMIF
pretrained của DRAKES. Reward là oracle ddG `ft` (hộp đen). Oracle `eval` dùng để báo cáo: Pred-ddG, %(ddG>0),
seq-recovery, scRMSD (ESMFold, giai đoạn phụ), Entropy, KL_path, J_low.

Dữ liệu ProteinDPO: 339 xương sống train + 10 valid + 12 test (wild-type), dài 33–74 acid amin.

| File | Nội dung |
|---|---|
| `finetune_selftm.py` | CONFIG, danh sách job, lõi thuật toán (SELF-TM + 5 họ baseline), đánh giá, ASHA, scRMSD, chạy, tổng hợp |
| `dataloader_proteindpo.py` | data pipeline: tải trọng số + pickle + file PDB từ zip DRAKES, đọc backbone, dựng băng xương sống `f_bank.pt` |
| `fmif/model.py` | kiến trúc ProteinMPNN-FMIF (thuần PyTorch) |
| `protein_oracle/oracle.py` | oracle ddG (thuần PyTorch) |
| `utils.py` | unpickler giới hạn để nạp checkpoint / pickle gốc, đọc file trên HTTP Range |
| `results/` | kết quả đã gộp của đợt quét S2 (`results.csv` 277 dòng, `table_F_final.csv`, `log.txt`) và `published_baselines.csv` (số công bố của DRAKES, SDPO, mô hình gốc, kèm nguồn) |
| `visualize_results.py` | vẽ kết quả trong `results/` → `figures/` (`protein_tatca.png`, `protein_selftm.png`) |
| `env.sh` | cài thư viện |

## Data

```bash
python dataloader_proteindpo.py              # ~105 MB; thêm --rebuild để dựng lại f_bank.pt
```

| Nhóm | File (trong `data_and_model/`) |
|---|---|
| Dataset (**có trong repo**) | `proteindpo_data/processed_data/dpo_{train,valid,test}_dict_wt.pkl` + `proteindpo_data/AlphaFold_model_PDBs/` (361 file) |
| Trọng số (tự tải) | `pmpnn/outputs/pretrained_if_model.pt`, `protein_rewardbp/{finetuned,zeroalpha}_if_model.ckpt`, `protein_oracle/outputs/reward_oracle_{ft,eval}.pt` |

`f_bank.pt` (băng xương sống: X, mask, ridx, chuỗi gốc, độ dài, tên, split — đệm tới F_K = 80) được dựng một lần từ
361 file PDB và lưu ở `data_and_model/selftm_processed/protein/`, nên các phiên sau không phải đọc lại PDB.

## Kết quả

```bash
python visualize_results.py                # đọc results/, ghi figures/*.png (vài giây, không cần GPU)
```

Dữ liệu hiện có chỉ gồm SELF-TM: 18 cấu hình S2 × 2 λ, seed 0, 34 job (2 job không có dòng kết quả nào), trong đó 26 job chạy đủ ngân
sách. Số đo của SELF-TM lấy từ các cột `@fm` = đánh giá lại bằng bộ lấy mẫu flow-matching chính thức của DRAKES, chính là cách DRAKES
và SDPO đo trong bài báo (pipeline đã đối chiếu với số công bố của DRAKES, xem phần đầu `finetune_selftm.py`). Hình lấy **trung vị của
26 lần chạy** (vạch mảnh = min–max); scRMSD chỉ có cho 17 lần được gập bằng ESMFold. Chưa có seed mới nên chưa có phép "chọn cấu hình rồi đo
lại" như ở DNA.

**So sánh toàn bộ phương pháp** (biểu đồ cột, mỗi ô một thước đo như Bảng 2 của SDPO): 11 phương pháp trong bài báo và SELF-TM (trung vị 26 lần chạy). Success Rate và Entropy chưa được SELF-TM tính nên để "—".

![protein_tatca](figures/protein_tatca.png)

**Ảnh hưởng của từng siêu tham số** (ý nghĩa λ, α, ε, temper, buf, n_sub, lr: xem bảng trong [README của DNA](../selftm_dna/README.md)).
Mỗi cột là trung vị của nhóm thấp / vừa / cao, đo tại bước 188 (1/4 ngân sách) bằng bộ lấy mẫu của SELF-TM nên số thấp hơn hình so sánh toàn bộ phương pháp;
chỉ 34 job nên mỗi nhóm chỉ vài job (nhóm buf cao chỉ có 3).

![protein_selftm](figures/protein_selftm.png)

## Chạy đợt quét s2 (6 account Kaggle, GPU T4 × 2, bật Internet)

```bash
python finetune_selftm.py --shard k        # account k = 0 … 5; thay cho selftm_s2p_file{k}.py
python finetune_selftm.py --merge --results-dir <thư mục chứa results*.jsonl của 6 account>   # thay GOP_selftm_s2p.py
```

- 18 cấu hình S2 (Latin hypercube log-uniform trên 6 núm: α 0,03–0,3; lr 2e-5–5e-4; buf 2–32; ε 0,03–0,5;
  temper 0,05–1,0; n_sub 2–12) × 2 λ {0,00625; 0,0125} × 1 seed = **36 job, 6 job/account**.
- Thời gian đo được 200,4 phút/job. Mỗi account mất tối đa 10,0 giờ, kỳ vọng ~5,0 giờ.
- ASHA dừng sớm cấu hình kém ở bước 188 và 376 (giữ nửa trên mỗi lần, eta = 2); ngưỡng ghi ở `sha.json`.
- Ngân sách khớp nhau ở mọi cấu hình: `steps = 750`, `every = 94`, 4 xương sống × 32 chuỗi -> 96k lần gọi reward mỗi job.
- scRMSD (ESMFold ~2,6 GB) là **giai đoạn phụ** chạy sau khi mọi job đã xong và kết quả đã ghi ra đĩa; lỗi ở giai
  đoạn này không ảnh hưởng kết quả chính.

Kết quả ghi vào `outputs/hupo_results_s2p_s<k>/`: `log.txt`, `results.jsonl`, `results.csv`, `table_F_final.csv`,
`partF.png`, `samples/`, `models/`, `cache/`. Gửi `log.txt` + `results.jsonl` của cả 6 account rồi gộp bằng `--merge`.
