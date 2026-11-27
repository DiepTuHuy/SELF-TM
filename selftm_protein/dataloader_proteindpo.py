"""Data pipeline bài protein (DRAKES inverse folding; dữ liệu ProteinDPO: 339 xương sống train + 10 valid + 12 test).

   Tải từ zip dữ liệu chính thức của DRAKES (đọc mục lục bằng HTTP Range, chỉ ~105 MB): 5 trọng số (FMIF pretrained,
   DRAKES, DRAKES α=0, 2 oracle ddG) + 3 pickle ProteinDPO + các file PDB AlphaFold cần dùng, xếp đúng bố cục
   BASE_PATH của DRAKES (<data_dir>/pmpnn, protein_rewardbp, protein_oracle, proteindpo_data). Rồi đọc backbone
   N/CA/C/O từ PDB và dựng "băng xương sống" f_bank.pt (X, mask, ridx, chuỗi gốc, độ dài, tên, split).

   Thứ tự tìm file: <data_dir> -> data_and_model/ của repo -> output/cache -> /kaggle/input; thiếu thì tải.
   Chạy riêng:  python dataloader_proteindpo.py [--data-dir DIR]
   finetune_selftm.py gọi prepare() và find_raw(), tự tải phần còn thiếu."""
import os, sys, glob, time, zlib, struct, shutil, traceback
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                  # chạy trực tiếp file này từ thư mục khác vẫn import được
    sys.path.insert(0, _HERE)

from utils import _HTTPFile, safe_load, safe_pkl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DATA = os.path.normpath(os.path.join(HERE, "..", "data_and_model"))   # dữ liệu đi kèm repo
DEFAULT_DATA_DIR = "/tmp/data_and_model" if os.path.isdir("/kaggle/working") else REPO_DATA   # nơi tải về
F_URL = ("https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip"
         "?rlkey=yf7w0pm64tlypwsewqc01wmfq&dl=1")    # link dữ liệu chính thức trong README của DRAKES
F_ALPHA = "ACDEFGHIKLMNPQRSTVWYX"   # 21 chữ (X = chưa biết). MASK = 21 -> vocab của mô hình = 22


_LOG = [lambda s: print(s, flush=True)]


def log(*a):
    """Ghi log qua hàm của file chính (finetune_selftm.py gọi set_logger(log)); chạy riêng thì in ra màn hình."""
    _LOG[0](" ".join(str(x) for x in a))


def set_logger(fn):
    _LOG[0] = fn


# ---- lấy dữ liệu: /kaggle/input -> thư mục tạm -> Dropbox (zip 5.66 GB, mục lục qua HTTP Range; chỉ ~105 MB) ----
_FZ = "data_and_model/"
F_RAW = {"if_pre.pt": _FZ + "pmpnn/outputs/pretrained_if_model.pt",
         "if_drakes.ckpt": _FZ + "protein_rewardbp/finetuned_if_model.ckpt",
         "if_drakes0.ckpt": _FZ + "protein_rewardbp/zeroalpha_if_model.ckpt",
         "orc_ft.pt": _FZ + "protein_oracle/outputs/reward_oracle_ft.pt",
         "orc_eval.pt": _FZ + "protein_oracle/outputs/reward_oracle_eval.pt",
         "train_wt.pkl": _FZ + "proteindpo_data/processed_data/dpo_train_dict_wt.pkl",
         "valid_wt.pkl": _FZ + "proteindpo_data/processed_data/dpo_valid_dict_wt.pkl",
         "test_wt.pkl": _FZ + "proteindpo_data/processed_data/dpo_test_dict_wt.pkl"}
F_PDB_DIR = _FZ + "proteindpo_data/AlphaFold_model_PDBs/"
F_MODELS = {"if_pre": "if_pre.pt", "if_drakes": "if_drakes.ckpt", "if_drakes0": "if_drakes0.ckpt"}
AA3 = {"ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K",
       "LEU": "L", "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S", "THR": "T", "VAL": "V",
       "TRP": "W", "TYR": "Y", "MSE": "M", "SEC": "C", "PYL": "K"}


def raw_rel(nm):
    """Đường dẫn của file gốc (tên ngắn trong F_RAW) theo bố cục BASE_PATH của DRAKES."""
    return F_RAW[nm].split("/", 1)[1]


def work_dir(data_dir):
    return os.path.join(data_dir, "selftm_processed", "protein")


def find_raw(nm, data_dir=DEFAULT_DATA_DIR, cache=None):
    """Đường dẫn file gốc nm (tên ngắn trong F_RAW, vd. 'if_pre.pt'), hoặc None."""
    rel = raw_rel(nm)
    c = [os.path.join(data_dir, rel), os.path.join(REPO_DATA, rel)]
    c += [os.path.join(d, nm) for d in (cache, work_dir(data_dir)) if d]    # tên ngắn: bố cục của các bản cũ
    return _find_file(nm, c + sorted(glob.glob(f"/kaggle/input/**/{rel}", recursive=True)))


def pdb_path(w, data_dir=DEFAULT_DATA_DIR):
    """File PDB w (tên như trong pickle ProteinDPO) nếu đã có, hoặc None."""
    rel = F_PDB_DIR.split("/", 1)[1]
    for p in (os.path.join(data_dir, rel, w), os.path.join(REPO_DATA, rel, w),
              os.path.join(work_dir(data_dir), "pdb", w.replace("/", "_"))):
        if os.path.exists(p):
            return p
    return None


_FCACHE = {}


def f_zip():
    """Mục lục zip (không tải nội dung)."""
    if "idx" not in _FCACHE:
        import zipfile
        hf = _HTTPFile(F_URL)
        log(f"[DRAKES] zip {hf.size / 1e9:.2f} GB; đọc mục lục qua HTTP Range …")
        _FCACHE["hf"] = hf
        _FCACHE["idx"] = {i.filename: i for i in zipfile.ZipFile(hf).infolist()}
        log(f"[DRAKES] mục lục: {len(_FCACHE['idx'])} mục")
    return _FCACHE["idx"]


def _f_one(hf, zi, out):
    """Tải + giải nén luồng MỘT mục (một yêu cầu Range), kiểm CRC."""
    hf.seek(zi.header_offset)
    h = hf.read(30)
    assert h[:4] == b"PK\x03\x04", "sai header zip"
    nl, el = struct.unpack("<HH", h[26:30])
    start = zi.header_offset + 30 + nl + el
    r = hf._open(start, start + zi.compress_size - 1)
    d = zlib.decompressobj(-15) if zi.compress_type == 8 else None
    crc, n = 0, 0
    try:
        with open(out + ".part", "wb") as g:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                b = d.decompress(chunk) if d else chunk
                g.write(b); crc = zlib.crc32(b, crc); n += len(b)
            if d:
                b = d.flush(); g.write(b); crc = zlib.crc32(b, crc); n += len(b)
    finally:
        r.close()
    if n != zi.file_size or crc != zi.CRC:
        raise IOError(f"sai kích thước/CRC ({n} vs {zi.file_size})")
    os.replace(out + ".part", out)
    return n


def _f_many(items):
    """Tải NHIỀU mục nằm LIỀN NHAU trong zip bằng MỘT yêu cầu Range (hàng trăm file PDB cùng một thư mục):
       mở luồng từ mục đầu, đọc tuần tự, bỏ qua vùng không cần, đóng luồng sau mục cuối (phần còn lại của zip
       KHÔNG bị tải). Lỗi -> gọi lại tải từng file."""
    items = sorted(items, key=lambda z: z[0].header_offset)
    hf = _FCACHE["hf"]
    pos = items[0][0].header_offset
    r = hf._open(pos, hf.size - 1)
    tot = 0
    try:
        def rd(n):
            b = b""
            while len(b) < n:
                c = r.read(n - len(b))
                if not c:
                    raise IOError("luồng zip kết thúc sớm")
                b += c
            return b

        def skip(n):
            while n > 0:
                c = r.read(min(n, 1 << 20))
                if not c:
                    raise IOError("luồng zip kết thúc sớm")
                n -= len(c)
        for zi, out in items:
            skip(zi.header_offset - pos)
            pos = zi.header_offset
            h = rd(30)
            pos += 30
            assert h[:4] == b"PK\x03\x04", "sai header zip"
            nl, el = struct.unpack("<HH", h[26:30])
            skip(nl + el)
            pos += nl + el
            d = zlib.decompressobj(-15) if zi.compress_type == 8 else None
            crc, n, left = 0, 0, zi.compress_size
            with open(out + ".part", "wb") as g:
                while left > 0:
                    c = r.read(min(left, 1 << 22))
                    if not c:
                        raise IOError("luồng zip kết thúc sớm")
                    left -= len(c); pos += len(c)
                    b = d.decompress(c) if d else c
                    g.write(b); crc = zlib.crc32(b, crc); n += len(b)
                if d:
                    b = d.flush(); g.write(b); crc = zlib.crc32(b, crc); n += len(b)
            if n != zi.file_size or crc != zi.CRC:
                raise IOError(f"sai kích thước/CRC {os.path.basename(out)}")
            os.replace(out + ".part", out)
            tot += n
    finally:
        r.close()
    return tot


def _find_file(name, extra=()):
    for p in list(extra) + sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)):
        if os.path.exists(p):
            return p
    return None


def parse_pdb_backbone(path):
    """Backbone N/CA/C/O + chuỗi từ file PDB. Trả (X [N,4,3], seq) hoặc None.
       Thứ tự nguyên tử PHẢI là [N, CA, C, O] — ProteinFeatures dùng X[:,:,0]=N, 1=CA, 2=C, 3=O.
       Chỉ giữ residue ĐỦ 4 nguyên tử (y như ProteinStructureDataset gốc)."""
    want = ("N", "CA", "C", "O")
    res, order = {}, []
    with open(path, errors="replace") as fh:
        for ln in fh:
            if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
                continue
            nm = ln[12:16].strip()
            if nm not in want or ln[16] not in (" ", "A"):
                continue
            key = (ln[21], ln[22:26].strip(), ln[26])
            if key not in res:
                res[key] = {"aa": ln[17:20].strip()}
                order.append(key)
            try:
                res[key][nm] = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            except ValueError:
                continue
    keep = [k for k in order if all(a in res[k] for a in want)]
    if not keep:
        return None
    chains = {k[0] for k in keep}
    if len(chains) > 1:
        best = max(chains, key=lambda ch: sum(1 for k in keep if k[0] == ch))
        keep = [k for k in keep if k[0] == best]
    X = np.array([[res[k][a] for a in want] for k in keep], dtype=np.float32)
    return X, "".join(AA3.get(res[k]["aa"], "X") for k in keep)


def _seq_to_idx(sq):
    ix = F_ALPHA.index("X")
    return [F_ALPHA.index(c) if c in F_ALPHA else ix for c in sq]


def prepare(data_dir=DEFAULT_DATA_DIR, cache=None, F_K=80, log_fn=None, warns=None):
    """Chuẩn bị MỘT lần ở luồng chính: tải 5 trọng số + 3 pickle + các file PDB cần dùng, rồi dựng băng xương sống
       (lưu bank.pt để phiên sau khỏi đọc lại 361 file PDB).
       data_dir: nơi tìm / tải file gốc (bố cục BASE_PATH của DRAKES) | cache: output/cache của lần chạy
       (None = work_dir(data_dir)) | F_K: độ dài đệm | warns: danh sách cảnh báo của file chính."""
    if log_fn is not None:
        set_logger(log_fn)
    WARNS = warns if warns is not None else []
    F_DIR = work_dir(data_dir)
    CACHE = cache or F_DIR
    os.makedirs(F_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    pb = _find_file("f_bank.pt", [os.path.join(CACHE, "f_bank.pt"), os.path.join(F_DIR, "f_bank.pt")])
    need_w = [nm for nm in F_RAW if nm.endswith((".pt", ".ckpt"))
              and not find_raw(nm, data_dir, CACHE)]
    need_p = [] if pb else [nm for nm in F_RAW if nm.endswith(".pkl")
                            and not find_raw(nm, data_dir, CACHE)]
    if need_w or need_p:
        zi = f_zip()
        hf = _FCACHE["hf"]
        for nm in need_w + need_p:
            dst = os.path.join(data_dir, raw_rel(nm))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            for att in range(3):
                try:
                    t0 = time.time()
                    n = _f_one(hf, zi[F_RAW[nm]], dst)
                    log(f"[DRAKES] tải {nm}: {n / 1e6:.1f} MB trong {time.time() - t0:.0f}s")
                    break
                except Exception:
                    log(f"[DRAKES] lỗi tải {nm} (lần {att + 1}):\n" + traceback.format_exc())
                    if att == 2:
                        raise
    if pb:
        log(f"[DRAKES] dùng lại băng xương sống có sẵn: {pb}")
        _FCACHE["bank_path"] = pb
        return
    #  cần những file PDB nào?
    dicts = {sp: safe_pkl(find_raw(f"{sp}_wt.pkl", data_dir, CACHE))
             for sp in ("train", "valid", "test")}
    wants = sorted({v[1] for dd in dicts.values() for v in dd.values()})
    pdir = os.path.join(data_dir, F_PDB_DIR.split("/", 1)[1])     # bố cục của DRAKES
    todo, zi = [], None
    for w in wants:
        if pdb_path(w, data_dir):
            continue
        out = os.path.join(pdir, w)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        zi = zi or f_zip()                  # chỉ đọc mục lục zip khi thật sự thiếu file
        key = F_PDB_DIR + w
        if key not in zi:
            WARNS.append(f"zip thiếu file PDB {w}")
            continue
        todo.append((zi[key], out))
    if todo:
        t0 = time.time()
        try:
            n = _f_many(todo)
            log(f"[DRAKES] tải {len(todo)} file PDB trong MỘT yêu cầu Range: {n / 1e6:.1f} MB,"
                f" {time.time() - t0:.0f}s")
        except Exception:
            log(f"[DRAKES] tải gộp PDB lỗi -> tải từng file:\n" + traceback.format_exc())
            hf = _FCACHE["hf"]
            for z, out in todo:
                if not os.path.exists(out):
                    _f_one(hf, z, out)
            log(f"[DRAKES] tải {len(todo)} file PDB (từng file) trong {time.time() - t0:.0f}s")
    #  dựng băng
    Xs, mks, rix, nats, Ls, names, split, nbad = [], [], [], [], [], [], [], []
    for sp in ("train", "valid", "test"):
        for nm in sorted(dicts[sp].keys()):
            v = dicts[sp][nm]
            seq, pdb = v[0], v[1]
            p = pdb_path(pdb, data_dir)
            got = parse_pdb_backbone(p) if p else None
            if got is None or len(got[1]) < len(seq) or len(seq) > F_K:
                nbad.append(f"{sp}:{nm}(L={len(seq)},pdb={'thiếu' if got is None else len(got[1])})")
                continue
            X = np.zeros((F_K, 4, 3), dtype=np.float32)
            L = len(seq)
            X[:L] = got[0][:L]                      # như featurize gốc: lấy L residue ĐẦU của cấu trúc
            mk = np.zeros(F_K, dtype=np.float32); mk[:L] = 1.0
            ri = np.full(F_K, -100, dtype=np.int64); ri[:L] = np.arange(L)
            na = np.zeros(F_K, dtype=np.int64); na[:L] = _seq_to_idx(seq)
            Xs.append(X); mks.append(mk); rix.append(ri); nats.append(na); Ls.append(L)
            names.append(nm); split.append(sp)
    if nbad:
        WARNS.append(f"bỏ {len(nbad)} protein (PDB thiếu/ngắn hơn chuỗi/dài hơn F_K): " + ", ".join(nbad[:10])
                     + (" …" if len(nbad) > 10 else ""))
    bank = dict(X=torch.from_numpy(np.stack(Xs)), mask=torch.from_numpy(np.stack(mks)),
                ridx=torch.from_numpy(np.stack(rix)), nat=torch.from_numpy(np.stack(nats)),
                L=torch.tensor(Ls, dtype=torch.long), names=names, split=split)
    dst = os.path.join(CACHE, "f_bank.pt")
    torch.save(bank, dst)
    _FCACHE["bank_path"] = dst
    cnt = {sp: split.count(sp) for sp in ("train", "valid", "test")}
    log(f"[DRAKES] băng xương sống: {len(names)} protein {cnt} | độ dài {min(Ls)}–{max(Ls)}"
        f" (TB {np.mean(Ls):.1f}; đệm tới F_K={F_K}) -> {dst}")


def _f_sd(path):
    """state_dict từ checkpoint của tác giả (bỏ tiền tố 'module.' của DistributedDataParallel)."""
    ck = safe_load(path)
    sd = ck
    if isinstance(ck, dict):
        for k in ("model_state_dict", "state_dict"):
            if k in ck and isinstance(ck[k], dict):
                sd = ck[k]
                break
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Data pipeline bài protein: tải từ zip DRAKES + dựng băng xương sống")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="thư mục dữ liệu (bố cục BASE_PATH của DRAKES)")
    ap.add_argument("--rebuild", action="store_true", help="dựng lại f_bank.pt dù đã có")
    a = ap.parse_args()
    data_dir = os.path.abspath(a.data_dir)
    pb = os.path.join(work_dir(data_dir), "f_bank.pt")
    if a.rebuild and os.path.exists(pb):
        os.remove(pb)
    warns = []
    prepare(data_dir, None, warns=warns)
    for w in warns:
        print("CẢNH BÁO:", w)
    for nm in F_RAW:
        print(f"{nm:16s} {find_raw(nm, data_dir) or '-'}")
    print(f"{'băng xương sống':16s} {_FCACHE.get('bank_path')}")
