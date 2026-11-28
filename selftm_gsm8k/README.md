# SELF-TM — GSM8K bằng mô hình ngôn ngữ masked diffusion

Bài thứ ba: **cùng giao thức s2 như hai benchmark DRAKES, chỉ đổi bài**. π_old là Qwen3-0.6B masked diffusion LM
(dLLM A2D-MDLM v0.1), prompt là một bài toán GSM8K. Reward = 1 nếu đáp số sinh ra đúng đáp số GSM8K, 0 nếu sai
(hộp đen, không gradient). Huấn luyện trên tập train (7 473 bài), đánh giá trên tập test.

| File | Nội dung |
|---|---|
| `finetune_selftm.py` | CONFIG, danh sách job, lõi thuật toán (SELF-TM + 5 họ baseline), đánh giá, ASHA, kế hoạch ngân sách, chạy, tổng hợp |
| `dataloader_gsm8k.py` | data pipeline: tải GSM8K train/test, tách đáp số, dựng từ vựng thu gọn V' |
| `models/qwen3_mdlm.py` | Qwen3 attention hai chiều + LoRA (thuần PyTorch) |
| `oracle.py` | reward: so đáp số (ưu tiên `\boxed{}`, rồi `####`, rồi số cuối cùng) |
| `env.sh` | cài thư viện |
| `visualize_data.py` | đặc điểm dataset → `figures/gsm8k_dulieu.png` (chỉ đọc `data_and_model/gsm8k/*.jsonl`, vài giây) |

## Data

```bash
python dataloader_gsm8k.py
```

Dataset `gsm8k/train.jsonl` + `gsm8k/test.jsonl` (**có trong repo**, 5 MB) lấy từ repo chính thức
[openai/grade-school-math](https://github.com/openai/grade-school-math). Trọng số Qwen3-0.6B (~1,2 GB) tự tải từ
Hugging Face (`dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`) khi chạy, cache trong `~/.cache/huggingface`.

## Chạy

```bash
python finetune_selftm.py                  # một máy chạy hết; chạy lại đúng lệnh này để tiếp tục
python finetune_selftm.py --quick          # bản siêu nhỏ để kiểm mã, không cần mạng (số liệu vô nghĩa)
python finetune_selftm.py --shard k --nshard N      # chia cho N máy / account
```

- Tự nhận thiết bị: GPU NVIDIA (CUDA) > MPS > CPU. Trên GPU dùng fp16 (autocast + GradScaler), có bước tự kiểm AMP
  ở đầu chương trình; lệch quá ngưỡng thì tự chuyển fp32.
- Mỗi phiên tối đa `MAX_HOURS = 10` giờ. Gần hết giờ, job đang chạy **lưu trạng thái** (`ckpt/`) rồi dừng; chạy lại
  đúng lệnh cũ thì job dở chạy tiếp từ lô đã lưu, job đã xong không chạy lại.
- Phiên đầu đo tốc độ rồi lập kế hoạch (`plan.json`): chọn số cấu hình S2 và số lô/job sao cho tổng khoảng
  `G_TOTAL_HOURS = 50` giờ, giữ ít nhất `G_MIN_STEPS = 48` lô/job. Các phiên sau dùng lại `plan.json`.

Ba điểm khác so với hai benchmark kia, đều do kích thước bài (ghi rõ trong phần đầu `finetune_selftm.py`):
từ vựng thu gọn V' (3 072 token, chọn từ dữ liệu nên mọi máy có cùng V'); tinh chỉnh bằng LoRA (r = 16, B = 0 nên
π_θ = π_old đúng từng bit ở bước 0); và λ = (0,125; 0,5) thay cho (0,00625; 0,0125) vì reward ở đây là 0/1.

Kết quả ghi vào `outputs/hupo_results_s2g/`: `log.txt`, `results.jsonl`, `results.csv`, `table_G_final.csv`,
`partG.png`, `samples/`, `models/`, `cache/`, `plan.json`, `sha.json`.

## Đặc điểm dataset

```bash
python visualize_data.py                   # ghi figures/gsm8k_dulieu.png
```

![gsm8k_dulieu](figures/gsm8k_dulieu.png)

7 473 bài huấn luyện + 1 319 bài kiểm tra; đề trung vị 42 từ; hơn nửa số bài cần 2–3 phép tính; gần một nửa đáp số có 2 chữ số.
