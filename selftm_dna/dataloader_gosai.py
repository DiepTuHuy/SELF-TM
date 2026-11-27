"""Data pipeline bài DNA (enhancer HepG2; dữ liệu Gosai et al. 2023 qua DRAKES, Wang et al. ICLR'25).

   Bước 1 (tải): zip dữ liệu chính thức của DRAKES (5,66 GB trên Dropbox) — đọc mục lục bằng HTTP Range rồi chỉ
   tải 7 file cần dùng, xếp đúng bố cục BASE_PATH của DRAKES:  <data_dir>/mdlm/...
   Bước 2 (chuẩn hoá): checkpoint gốc -> bản gọn drk_*.pt (chỉ tensor, nạp lại bằng weights_only=True); bảng
   gosai_all.csv -> drk_stats.pt (thống kê HepG2 + phổ 3-mer của top 0.1%).

   Thứ tự tìm file: /kaggle/input -> <data_dir> -> data_and_model/ của repo; thiếu thì tải.
   Chạy riêng:  python dataloader_gosai.py [--data-dir DIR] [--skip-oracle] [--download-only] [--keep-raw]
   finetune_selftm.py gọi prepare() / load() và tự tải phần còn thiếu."""
import os, sys, glob, time, zlib, struct, shutil, traceback
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                  # chạy trực tiếp file này từ thư mục khác vẫn import được
    sys.path.insert(0, _HERE)

from utils import _HTTPFile, safe_load

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DATA = os.path.normpath(os.path.join(HERE, "..", "data_and_model"))   # dữ liệu đi kèm repo
DEFAULT_DATA_DIR = "/tmp/data_and_model" if os.path.isdir("/kaggle/working") else REPO_DATA   # nơi tải về
D_URL = ("https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip"
         "?rlkey=yf7w0pm64tlypwsewqc01wmfq&dl=1")    # link dữ liệu chính thức trong README của DRAKES
D_L = 200                # chuỗi 200 nt (= D_L của finetune_selftm.py)


_LOG = [lambda s: print(s, flush=True)]


def log(*a):
    """Ghi log qua hàm của file chính (finetune_selftm.py gọi set_logger(log)); chạy riêng thì in ra màn hình."""
    _LOG[0](" ".join(str(x) for x in a))


def set_logger(fn):
    _LOG[0] = fn


# ---- lấy dữ liệu: /kaggle/input -> thư mục tạm -> Dropbox (zip 5.66 GB, đọc mục lục bằng HTTP Range, chỉ tải 7 file) ----
_ZP = "data_and_model/mdlm/"
D_RAW = {"pretrained.ckpt": _ZP + "outputs_gosai/pretrained.ckpt",
         "finetuned.ckpt": _ZP + "reward_bp_results_final/finetuned.ckpt",
         "zero_alpha.ckpt": _ZP + "reward_bp_results_final/zero_alpha.ckpt",
         "reward_oracle_ft.ckpt": _ZP + "outputs_gosai/lightning_logs/reward_oracle_ft.ckpt",
         "reward_oracle_eval.ckpt": _ZP + "outputs_gosai/lightning_logs/reward_oracle_eval.ckpt",
         "binary_atac_cell_lines.ckpt": _ZP + "gosai_data/binary_atac_cell_lines.ckpt",
         "gosai_all.csv": _ZP + "gosai_data/processed_data/gosai_all.csv"}
D_PROC = {"cnn_pre": "pretrained.ckpt", "cnn_drakes": "finetuned.ckpt", "cnn_drakes0": "zero_alpha.ckpt",
          "orc_ft": "reward_oracle_ft.ckpt", "orc_eval": "reward_oracle_eval.ckpt",
          "orc_atac": "binary_atac_cell_lines.ckpt", "stats": "gosai_all.csv"}


def raw_rel(name):
    """Đường dẫn của file gốc theo bố cục BASE_PATH của DRAKES (bỏ tiền tố data_and_model/ của zip)."""
    return D_RAW[name].split("/", 1)[1]


def work_dir(data_dir):
    """Thư mục bản gọn drk_*.pt (không vào output của lần chạy)."""
    return os.path.join(data_dir, "selftm_processed", "dna")


def _raw_cands(name, data_dir):
    rel = raw_rel(name)
    c = [os.path.join(data_dir, rel), os.path.join(REPO_DATA, rel), os.path.join(work_dir(data_dir), name)]
    if name.endswith(".csv"):
        c += [p + ".gz" for p in c[:2]]               # bản nén đi kèm repo (pandas đọc thẳng .csv.gz)
    return c + sorted(glob.glob(f"/kaggle/input/**/{rel}", recursive=True))


def _zip_extract(names, outdir):
    """Tải các file trong zip DRAKES (giải nén luồng + kiểm CRC) vào outdir, giữ đường dẫn như trong zip."""
    import zipfile
    hf = _HTTPFile(D_URL)
    z = zipfile.ZipFile(hf)
    info = {i.filename: i for i in z.infolist()}
    for nm in names:
        zi = info[D_RAW[nm]]
        out = os.path.join(outdir, raw_rel(nm))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        need = zi.file_size * 1.05 + 1e9
        if shutil.disk_usage(outdir).free < need:
            raise RuntimeError(f"Thiếu đĩa ở {outdir} cho {nm} ({zi.file_size / 1e9:.1f} GB)")
        for attempt in range(3):
            try:
                t0 = time.time()
                hf.seek(zi.header_offset)
                h = hf.read(30)
                assert h[:4] == b"PK\x03\x04", "sai header zip"
                nl, el = struct.unpack("<HH", h[26:30])
                start = zi.header_offset + 30 + nl + el
                r = hf._open(start, start + zi.compress_size - 1)
                d = zlib.decompressobj(-15) if zi.compress_type == 8 else None
                crc, n = 0, 0
                with open(out + ".part", "wb") as g:
                    while True:
                        chunk = r.read(1 << 22)
                        if not chunk:
                            break
                        b = d.decompress(chunk) if d else chunk
                        g.write(b); crc = zlib.crc32(b, crc); n += len(b)
                    if d:
                        b = d.flush(); g.write(b); crc = zlib.crc32(b, crc); n += len(b)
                r.close()
                if n != zi.file_size or crc != zi.CRC:
                    raise IOError(f"sai kích thước/CRC ({n} vs {zi.file_size})")
                os.replace(out + ".part", out)
                log(f"[DRAKES] tải {nm}: {n / 1e6:.0f} MB trong {time.time() - t0:.0f}s")
                break
            except Exception:
                log(f"[DRAKES] lỗi tải {nm} (lần {attempt + 1}):\n" + traceback.format_exc())
                if attempt == 2:
                    raise



def _find_file(name, extra=()):
    for p in list(extra) + sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)):
        if os.path.exists(p):
            return p
    return None


def _d_convert(key, path):
    """File gốc -> bản gọn (chỉ tensor; nạp lại được bằng weights_only=True)."""
    if key.startswith("cnn"):
        ck = safe_load(path)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        out = {k[len("backbone."):]: v.float() for k, v in sd.items() if k.startswith("backbone.")}
        assert len(out) == 129, f"{path}: {len(out)} khoá backbone"
        return {"sd": out}
    if key.startswith("orc"):
        ck = safe_load(path)
        hp = ck["hyper_parameters"]
        mp, tp = hp["model_params"], hp["train_params"]
        assert mp["model_type"] == "EnformerPretrainedModel", mp
        assert mp.get("crop_len", 0) == 0 and mp.get("final_pool_func", "avg") == "avg", mp
        if tp["task"] == "regression":
            assert str(tp["loss"]).lower() == "mse", tp
        tasks = [str(t) for t in hp.get("data_params", {}).get("tasks", {}).get("name", [])]
        return {"n_tasks": int(mp["n_tasks"]), "n_tr": int(mp.get("n_transformers", 11)),
                "act": "sigmoid" if tp["task"] == "binary" else "none", "tasks": tasks,
                "sd": {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}}
    if key == "stats":
        import pandas as pd
        df = pd.read_csv(path, usecols=["seq", "hepg2"])
        h = df.hepg2.to_numpy()
        thr = float(np.quantile(h, 0.999))
        top = df.seq[h > thr].tolist()
        lut = np.full(256, 255, dtype=np.uint8)
        for i, ch in enumerate("ACGT"):
            lut[ord(ch)] = i
        tok = lut[np.frombuffer("".join(top).encode(), dtype=np.uint8)].reshape(len(top), -1).astype(np.int64)
        assert tok.shape[1] == D_L and tok.max() < 4
        idx = tok[:, :-2] * 16 + tok[:, 1:-1] * 4 + tok[:, 2:]
        return {"top3": torch.tensor(np.bincount(idx.ravel(), minlength=64), dtype=torch.float64),
                "n_top": len(top), "thr": thr, "n_all": len(h), "mean": float(h.mean()), "sd": float(h.std()),
                "q": {str(q): float(np.quantile(h, q)) for q in (0.5, 0.9, 0.99, 0.999)}, "max": float(h.max())}
    raise KeyError(key)


def prepare(data_dir=DEFAULT_DATA_DIR, cache=None, keep_weights=False, log_fn=None, keys=None, keep_raw=False):
    """Chuẩn bị các file gọn drk_*.pt (finetune_selftm.py gọi MỘT lần ở luồng chính, trước khi chạy job).
       data_dir: nơi tìm / tải file gốc | cache: output/cache của lần chạy (None = work_dir(data_dir)) |
       keep_weights: bản gọn của oracle (~2.1 GB) cũng vào cache | keys: tập con của D_PROC (None = cả 7) |
       keep_raw: giữ checkpoint gốc > 200 MB vừa tải (mặc định xoá sau khi đã có bản gọn)."""
    if log_fn is not None:
        set_logger(log_fn)
    D_DIR = work_dir(data_dir)
    CACHE = cache or D_DIR
    os.makedirs(D_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    todo = []
    for key, raw in D_PROC.items():
        if keys is not None and key not in keys:
            continue
        fn = f"drk_{key}.pt"
        if not _find_file(fn, [os.path.join(CACHE, fn), os.path.join(D_DIR, fn)]):
            todo.append((key, raw))
    need = [raw for key, raw in todo if not _find_file(raw, _raw_cands(raw, data_dir))]
    if need:
        log(f"[DRAKES] tải từ Dropbox (zip của tác giả) vào {data_dir}: {need}")
        _zip_extract(need, data_dir)
    for key, raw in todo:
        src = _find_file(raw, _raw_cands(raw, data_dir))
        t0 = time.time()
        obj = _d_convert(key, src)
        small = key.startswith("cnn") or key == "stats"
        dst = os.path.join(CACHE if (small or keep_weights) else D_DIR, f"drk_{key}.pt")
        torch.save(obj, dst)
        log(f"[DRAKES] {raw} -> {dst} ({time.time() - t0:.0f}s)")
        if raw in need and not keep_raw and raw.endswith(".ckpt") and os.path.getsize(src) > 2e8:
            os.remove(src)             # bỏ checkpoint gốc lớn vừa tải (đã có bản gọn)


def load(key, data_dir=DEFAULT_DATA_DIR, cache=None):
    """Nạp bản gọn drk_<key>.pt (tìm ở cache rồi work_dir(data_dir), rồi /kaggle/input)."""
    fn = f"drk_{key}.pt"
    D_DIR = work_dir(data_dir)
    p = _find_file(fn, [os.path.join(cache or D_DIR, fn), os.path.join(D_DIR, fn)])
    if p is None:
        raise FileNotFoundError(fn)
    return torch.load(p, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Data pipeline bài DNA: tải từ zip DRAKES + chuẩn hoá sang drk_*.pt")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="thư mục dữ liệu (bố cục BASE_PATH của DRAKES)")
    ap.add_argument("--skip-oracle", action="store_true",
                    help="bỏ 2 oracle Enformer ft/eval (2 × 2,76 GB); finetune_selftm.py sẽ tự tải khi cần")
    ap.add_argument("--download-only", action="store_true", help="chỉ tải file gốc, không chuẩn hoá")
    ap.add_argument("--keep-raw", action="store_true", help="giữ checkpoint gốc > 200 MB sau khi chuẩn hoá")
    a = ap.parse_args()
    data_dir = os.path.abspath(a.data_dir)
    keys = [k for k in D_PROC if not (a.skip_oracle and k in ("orc_ft", "orc_eval"))]
    if a.download_only:
        need = [D_PROC[k] for k in keys if not _find_file(D_PROC[k], _raw_cands(D_PROC[k], data_dir))]
        if need:
            _zip_extract(need, data_dir)
    else:
        prepare(data_dir, None, keys=keys, keep_raw=a.keep_raw)
    for k in keys:
        raw = _find_file(D_PROC[k], _raw_cands(D_PROC[k], data_dir))
        cmp = _find_file(f"drk_{k}.pt", [os.path.join(work_dir(data_dir), f"drk_{k}.pt")])
        print(f"{k:12s} gốc: {raw or '-'}\n{'':12s} gọn: {cmp or '-'}")
