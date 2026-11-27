"""Reward của bài GSM8K (vai trò "oracle" như ở DRAKES): 1 nếu đáp số sinh ra đúng đáp số GSM8K, 0 nếu sai.
   Ưu tiên \\boxed{}, rồi ####, rồi số cuối cùng. HỘP ĐEN: không gradient."""
import re


_NUMRE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_FRAC = re.compile(r"\\d?frac\{(-?\d+)\}\{(\d+)\}")


def _tonum(sx):
    try:
        return float(sx.replace(",", ""))
    except ValueError:
        return None


def g_extract(text):
    """(đáp số hoặc None, strict). strict = True nếu lấy được từ \\boxed{} hoặc ####. Thứ tự: \\boxed cuối cùng, rồi ####,
       rồi số cuối cùng của văn bản."""
    i = text.rfind("\\boxed{")
    if i >= 0:
        j, dep, k = i + 7, 1, i + 7
        while k < len(text) and dep > 0:
            dep += (text[k] == "{") - (text[k] == "}")
            k += 1
        inner = text[j:k - 1] if dep == 0 else text[j:]
        fr = _FRAC.search(inner)
        if fr:
            return _tonum(fr.group(1)) / _tonum(fr.group(2)), True
        m = _NUMRE.search(inner)
        if m:
            v = _tonum(m.group())
            if v is not None:
                return v, True
    i = text.rfind("####")
    if i >= 0:
        m = _NUMRE.search(text[i + 4:])
        if m:
            v = _tonum(m.group())
            if v is not None:
                return v, True
    nums = _NUMRE.findall(text)
    for t in reversed(nums):
        v = _tonum(t)
        if v is not None:
            return v, False
    return None, False


def g_correct(text, gold):
    v, st = g_extract(text)
    return (v is not None and abs(v - gold) <= 1e-6 * max(1.0, abs(gold))), st
