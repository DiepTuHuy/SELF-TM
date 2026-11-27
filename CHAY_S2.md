# Đợt s2 — quét tìm cấu hình thắng nhiều cột nhất

Mục tiêu duy nhất: **tối đa số cột thắng SDPO** trên cả hai bảng. Không có luật tiền đăng ký.

## Dán file nào vào đâu

| Account | File | Job | Xấu nhất | Kỳ vọng (ASHA) |
|---|---|---|---|---|
| 1–10 | `selftm_s2d_file{0..9}.py` | 12 | 9,0 giờ | ~4,5 giờ |
| 11–16 | `selftm_s2p_file{0..5}.py` | 6 | 10,0 giờ | ~5,0 giờ |

Dán cả file vào MỘT cell, bật Internet, GPU **T4 ×2**, không sửa gì. Chạy được song song cả 16.

Gộp sau: gắn `results.jsonl` của các account rồi chạy `GOP_selftm_s2d.py` / `GOP_selftm_s2p.py`.

## Vì sao chia 10 DNA / 6 protein

Thời gian **đo được**, không ước: DNA 90,5 phút/job, protein 200,4 phút/job. Mỗi account 2 GPU × 8 giờ:

| | phút/job | job/account |
|---|---|---|
| DNA | 90,5 | **10,6** |
| protein | 200,4 | **4,8** |

DNA rẻ hơn 2,2× **và** đang ở 1/6 (protein đã 3/6), nên phần lớn đất còn lại nằm ở DNA.

## Quét gì

| Núm | Khoảng | Cơ sở của khoảng |
|---|---|---|
| α (`step`) | **0,03 – 0,25** (DNA) · 0,03 – 0,3 (protein) | r14 (351 job): α ≥ .25 tệ hơn ở cả act_med và ATAC, ở cả 3 λ, không ngoại lệ. Vùng tốt .0625–.125; dưới .0625 chưa từng thử → mở xuống dưới, bỏ hẳn vùng đã bị loại. Protein chưa từng thử dưới .25 nên nghiêng hẳn về đó |
| `lr` | 2e-5 – 5e-4 | không có dữ liệu, chưa từng biến thiên → quét rộng |
| `buf` | 2 – 32 | không có dữ liệu → quét rộng |
| ε (`eps`) | 0,03 – 0,5 | r14 thử {.1,.2,.5}, chênh J_low nhỏ (~8%) nên là núm yếu; riêng motif thì eps=.05 (+0,015) rõ hơn eps=.5 (−0,085) → giữ cả đầu dưới |
| `temper` | 0,05 – 1,0 | không có dữ liệu → quét rộng |
| `n_sub` | 2 – 16 (DNA) · 2 – 12 | không có dữ liệu → quét rộng |

`temper` và `n_sub` là hai núm chi phối **đa dạng mẫu** — nhắm đúng vào Entropy (protein, thua 23,2 so với 42,3) và ATAC (DNA, thua 80,0 so với 94,8), hai cột thua đậm nhất.

Lấy mẫu **Latin hypercube log-uniform** 6 chiều thay vì lưới: 6 núm thì lưới 2 mức/núm đã là 64 cấu hình mà chưa thấy gì. Cổng kiểm xác nhận mỗi núm phủ đều cả 4 khoảng log (5/5/5/5 ở DNA).

- DNA: 20 cấu hình × 3 λ {0,0125 · 0,05 · 0,2} × 2 seed = **120 job**
- protein: 18 cấu hình × 2 λ {0,00625 · 0,0125} × 1 seed = **36 job**

λ chọn đúng các mốc g1 đã chạy cấu hình nền, nên **mốc so delta có sẵn, không tốn job nào**.

## ASHA — vì sao 156 job lại vừa 16 account

Dừng sớm cấu hình tệ ở 25% và 50% ngân sách, giữ nửa trên mỗi lần (SHA: Karnin+ 2013, Jamieson & Talwalkar 2016; ASHA: Li+ 2020). Dùng được nguyên vẹn vì file đã đánh giá sẵn mỗi 94 bước — không cần checkpoint.

Chi phí kỳ vọng mỗi cấu hình **0,50 job** thay vì 1,00 → gấp đôi số cấu hình trên cùng ngân sách.

Bản bất đồng bộ: mỗi job so điểm với các job đã ghi điểm ở **cùng rung + cùng λ**; chưa đủ 2 điểm thì cho đi tiếp. Xếp hạng bằng `reward` (có ở mọi mốc eval). Ngưỡng ghi ở `OUT/sha.json`.

Cổng kiểm **gọi thật** hàm đó 25 lần: nạp bảng 20 điểm 1..20 rồi thử từng giá trị → giữ đúng 11/21, ngưỡng đúng 11.

## Ngân sách khớp vẫn giữ

`steps=750`, `every=94`, `M=128` (DNA) / `32×4` (protein) **không đổi ở mọi cấu hình** — số lần gọi reward như nhau, không cấu hình nào được gọi nhiều hơn. `temper`, `n_sub`, `buf` chỉ đổi cách dùng mẫu đã có, không đổi số lần gọi. Cổng kiểm xác nhận.

## Chọn cấu hình sau khi chạy

Không nhét ngưỡng của SDPO vào file. Gửi tôi `results.jsonl` của các account, tôi đếm số cột thắng ngoài bảng — nơi tôi kiểm được từng con số.

Cột tính được ngay trong job: DNA `act_med@mdlm`, `atac_acc@mdlm`, `kmer3@mdlm`, `app_ll@mdlm` (4/6); protein `ddg_med@fm`, `pos_frac@fm` (2/6). Phần còn lại (JASPAR, Entropy, scRMSD, Success Rate) chạy C1/C2 cho vài cấu hình đầu bảng — mẫu đã được lưu sẵn vào `samples_mdlm/` và `samples_fm/`.
