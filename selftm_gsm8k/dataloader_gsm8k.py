"""Data pipeline bài GSM8K (Cobbe et al. 2021): 7473 bài train + 1319 bài test, tải từ repo chính thức của OpenAI.

   Mỗi bài -> (câu hỏi, lời giải đã bỏ chú thích <<…>>, đáp số). Từ vựng thu gọn V' cũng chọn từ DỮ LIỆU
   (g_build_vocab: tokenizer + lời giải GSM8K train), không phụ thuộc GPU nên mọi máy có cùng V'.
   Thứ tự tìm file: /kaggle/input -> <data_dir>/gsm8k -> data_and_model/gsm8k của repo; thiếu thì tải.
   Chạy riêng:  python dataloader_gsm8k.py [--data-dir DIR]"""
import os, sys, re, glob, json, time, shutil, collections
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                  # chạy trực tiếp file này từ thư mục khác vẫn import được
    sys.path.insert(0, _HERE)

from oracle import _tonum

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DATA = os.path.normpath(os.path.join(HERE, "..", "data_and_model"))   # dữ liệu đi kèm repo
DEFAULT_DATA_DIR = "/tmp/data_and_model" if os.path.isdir("/kaggle/working") else REPO_DATA   # nơi tải về
G_TRAIN_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"
G_TEST_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"


def _g_download(url, dst):
    import urllib.request
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    err = None
    for k in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(dst + ".part", dst)
            return dst
        except Exception as e:
            err = e
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"không tải được {url}: {err}")


def _g_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                gold = _tonum(r["answer"].split("####")[-1].strip().split()[0])
                sol = re.sub(r"<<[^>]*>>", "", r["answer"].split("####")[0]).strip()
                rows.append((r["question"].strip(), sol, gold))
    return rows


def _g_find(name):
    for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True):
        return p
    return None


def load_gsm8k(data_dir=DEFAULT_DATA_DIR):
    """(train, test): mỗi phần là list (câu hỏi, lời giải, đáp số)."""
    out = []
    for nm, url in (("train.jsonl", G_TRAIN_URL), ("test.jsonl", G_TEST_URL)):
        loc = [p for p in (os.path.join(data_dir, "gsm8k", nm), os.path.join(REPO_DATA, "gsm8k", nm))
               if os.path.exists(p) and os.path.getsize(p) > 0]
        p = _g_find(nm) or (loc[0] if loc else _g_download(url, os.path.join(data_dir, "gsm8k", nm)))
        out.append(_g_rows(p))
    return out


_G_FIXED = ["Step 1:", " Step 2:", " Step 3:", "\n", "\n\n", "**", "\\boxed{", "}", " The answer is", " The final answer is",
            " Let's", " First,", " Then,", " So,", " Therefore,", " Thus,", " Total", " total", "$", "\\(", "\\)", "\\[",
            "\\]", "\\times", "\\div", "\\frac", "\\text", " = ", " + ", " - ", " * ", " / ", "%", ".", ",", ":", ";",
            "?", "!", "(", ")", " dollars", " each", " per", " more", " less", " left", " has", " have", " had",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", " 0", " 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9"]


def g_build_vocab(tok, train, eos, pad, A, extra=()):
    """V' từ DỮ LIỆU (tokenizer + GSM8K train), xác định hoàn toàn: token ép (đặc biệt + chữ số + khung câu), rồi theo tần
       số giảm dần (lời giải ×3, câu hỏi ×1), hoà thì id nhỏ trước. Trả mảng id đầy đủ (tăng dần), len ≤ A."""
    cnt = collections.Counter()
    for q, sol, g in train:
        for t in tok(sol + f"\nThe final answer is \\boxed{{{g:g}}}.", add_special_tokens=False)["input_ids"]:
            cnt[t] += 3
        for t in tok(q, add_special_tokens=False)["input_ids"]:
            cnt[t] += 1
    forced = [eos, pad] + [int(t) for t in extra]
    for sx in _G_FIXED:
        forced += tok(sx, add_special_tokens=False)["input_ids"]
    keep = list(dict.fromkeys(forced))
    have = set(keep)
    for t, _ in sorted(cnt.items(), key=lambda z: (-z[1], z[0])):
        if len(keep) >= A:
            break
        if t not in have:
            keep.append(t); have.add(t)
    return np.array(sorted(keep[:A]), dtype=np.int64)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Data pipeline bài GSM8K: tải train/test + kiểm đáp số")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    a = ap.parse_args()
    tr, te = load_gsm8k(os.path.abspath(a.data_dir))
    print(f"GSM8K: train {len(tr)} bài, test {len(te)} bài -> {os.path.join(os.path.abspath(a.data_dir), 'gsm8k')}")
    print("ví dụ:", tr[0][0][:120], "| đáp số", tr[0][2])
