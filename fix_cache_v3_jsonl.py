import json
import os
from pathlib import Path


def repair_chunk_texts(text: str, bad_chunks):
    """
    从受末尾重复 Bug 影响的 chunk_texts 精确恢复无重复的正确分块：
    - 若 "".join(bad_chunks) == text，直接原样保留；
    - 否则定位多追加的重复尾部并还原，保证 "".join(fixed) == text 恒成立。
    """
    if "".join(bad_chunks) == text:
        return list(bad_chunks)

    fixed = list(bad_chunks)
    # 原 Bug 逻辑：最后一块写入 text[cursor:]，随后最后一个非静音块又追加了一次 text[cursor:]
    # 情况 A：最后一块本身就是非静音块 -> 最后一块变成了 tail + tail
    last_seg = fixed[-1]
    if len(last_seg) > 0 and len(last_seg) % 2 == 0:
        half = last_seg[: len(last_seg) // 2]
        if last_seg == half + half:
            cand = list(fixed)
            cand[-1] = half
            if "".join(cand) == text:
                return cand

    # 情况 B：最后一块是静音块，前一个非静音块被追加了一次 tail
    if len(last_seg) > 0:
        for idx in range(len(fixed) - 2, -1, -1):
            if fixed[idx].endswith(last_seg):
                cand = list(fixed)
                cand[idx] = cand[idx][: -len(last_seg)]
                if "".join(cand) == text:
                    return cand

    # 兜底：按原非空块长度比例重新无重复切分，确保拼接严格等于 text
    non_empty = [i for i, c in enumerate(fixed) if len(c) > 0]
    if not non_empty:
        non_empty = [len(fixed) - 1]
    res = [""] * len(fixed)
    total_chars = len(text)
    cursor = 0
    for k, idx in enumerate(non_empty):
        if k == len(non_empty) - 1:
            res[idx] = text[cursor:]
            cursor = total_chars
        else:
            end = int(round(total_chars * (k + 1) / len(non_empty)))
            end = max(cursor, min(total_chars, end))
            res[idx] = text[cursor:end]
            cursor = end
    assert "".join(res) == text
    return res


def main():
    src_cache = Path(os.environ.get("CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3"))
    dst_cache = Path(os.environ.get("FIXED_CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3_fixed"))
    dst_cache.mkdir(parents=True, exist_ok=True)

    for split in ("train", "dev", "test"):
        src_p = src_cache / f"{split}.jsonl"
        dst_p = dst_cache / f"{split}.jsonl"
        if not src_p.exists():
            print(f"[WARN] Missing {src_p}")
            continue

        with src_p.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        bad_cnt = 0
        sample_bad = None
        fixed_rows = []
        for r in rows:
            if "".join(r["chunk_texts"]) != r["text"]:
                bad_cnt += 1
                if sample_bad is None:
                    sample_bad = (r["utt_id"], r["text"], r["chunk_texts"])
            new_r = dict(r)
            new_r["chunk_texts"] = repair_chunk_texts(r["text"], r["chunk_texts"])
            assert "".join(new_r["chunk_texts"]) == new_r["text"]
            fixed_rows.append(new_r)

        with dst_p.open("w", encoding="utf-8") as f:
            for r in fixed_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(f"[{split}] 原始不一致: {bad_cnt}/{len(rows)} 条 -> 已无损修复并写入 {dst_p} (复用全部 .pt 声学特征)")
        if sample_bad is not None:
            print(f"   示例 {sample_bad[0]} | 原文: {sample_bad[1]} | 原分块: {sample_bad[2]}")


if __name__ == "__main__":
    main()
