import math
import re
from typing import Dict, List, Set, Tuple


def normalize_zh_text(text: str) -> str:
    """去除空格与常见标点，保留中文字符与字母数字"""
    text = text.strip()
    text = re.sub(r"[\s，。！？、；：“”‘’（）()\[\]【】,.!?;:\-—…]+", "", text)
    return text.lower()


def levenshtein_align(ref: str, hyp: str) -> Tuple[int, List[Tuple[str, int, int]]]:
    """
    确定性最小编辑距离对齐：
    每项为 (op, ref_idx, hyp_idx)，op in {'M', 'S', 'D', 'I'}
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "I"

    for i in range(1, n + 1):
        r_ch = ref[i - 1]
        for j in range(1, m + 1):
            h_ch = hyp[j - 1]
            sub_cost = 0 if r_ch == h_ch else 1
            best = dp[i - 1][j - 1] + sub_cost
            op = "M" if sub_cost == 0 else "S"

            if dp[i - 1][j] + 1 < best:
                best = dp[i - 1][j] + 1
                op = "D"
            if dp[i][j - 1] + 1 < best:
                best = dp[i][j - 1] + 1
                op = "I"

            dp[i][j] = best
            bt[i][j] = op

    path: List[Tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in ("M", "S"):
            path.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "D":
            path.append(("D", i - 1, -1))
            i -= 1
        else:
            path.append(("I", -1, j - 1))
            j -= 1
    path.reverse()
    return dp[n][m], path


def get_boundary_char_indices(ref_chunks: List[str]) -> Tuple[str, Set[int]]:
    """
    标记所有紧邻 chunk 边界的参考字索引（每非空块尾字 + 下一非空块首字）
    """
    cleaned = [normalize_zh_text(c) for c in ref_chunks]
    full_ref = "".join(cleaned)
    boundary_indices: Set[int] = set()

    offset = 0
    non_empty_spans: List[Tuple[int, int]] = []
    for seg in cleaned:
        if len(seg) > 0:
            non_empty_spans.append((offset, offset + len(seg) - 1))
            offset += len(seg)

    for idx in range(len(non_empty_spans) - 1):
        _, end_i = non_empty_spans[idx]
        start_next, _ = non_empty_spans[idx + 1]
        boundary_indices.add(end_i)
        boundary_indices.add(start_next)

    return full_ref, boundary_indices


def compute_streaming_metrics(
    ref_chunks_list: List[List[str]],
    hyp_texts: List[str],
) -> Dict[str, float]:
    """
    计算论文完整识别指标：
    - CER (%) 以及精确的 S / D / I 错误率 (%) 和计数
    - Boundary-Char CER (%) / Non-Boundary-Char CER (%)
    """
    total_ref_chars = 0
    total_s = 0
    total_d = 0
    total_i = 0

    boundary_ref_chars = 0
    boundary_errors = 0

    non_boundary_ref_chars = 0
    non_boundary_errors = 0

    for ref_chunks, hyp_raw in zip(ref_chunks_list, hyp_texts):
        ref_full, b_indices = get_boundary_char_indices(ref_chunks)
        hyp_full = normalize_zh_text(hyp_raw)
        if len(ref_full) == 0:
            continue

        _, path = levenshtein_align(ref_full, hyp_full)
        total_ref_chars += len(ref_full)

        last_ref_idx = -1
        for op, r_idx, _ in path:
            if op == "S":
                total_s += 1
            elif op == "D":
                total_d += 1
            elif op == "I":
                total_i += 1

            if r_idx >= 0:
                last_ref_idx = r_idx
                if r_idx in b_indices:
                    boundary_ref_chars += 1
                    if op != "M":
                        boundary_errors += 1
                else:
                    non_boundary_ref_chars += 1
                    if op != "M":
                        non_boundary_errors += 1
            elif op == "I":
                if last_ref_idx in b_indices:
                    boundary_errors += 1
                else:
                    non_boundary_errors += 1

    total_edits = total_s + total_d + total_i
    denom = max(total_ref_chars, 1)

    return {
        "cer": round(100.0 * total_edits / denom, 3),
        "sub_rate": round(100.0 * total_s / denom, 3),
        "del_rate": round(100.0 * total_d / denom, 3),
        "ins_rate": round(100.0 * total_i / denom, 3),
        "sub_cnt": total_s,
        "del_cnt": total_d,
        "ins_cnt": total_i,
        "boundary_cer": round(100.0 * boundary_errors / max(boundary_ref_chars, 1), 3),
        "non_boundary_cer": round(100.0 * non_boundary_errors / max(non_boundary_ref_chars, 1), 3),
        "total_ref_chars": total_ref_chars,
        "boundary_ref_chars": boundary_ref_chars,
    }


def compute_wait_stats(wait_steps_list: List[int], step_ms: float = 120.0) -> Dict[str, float]:
    """
    计算合并等待时间统计（组内首个 2x 声学状态到该组 token 输出的等待步数与毫秒数）：
    - 合并 k 个状态（k in 1..4）时，首状态等待 k-1 个 2x 声学步（每步 120ms for Paraformer LFR 60ms）。
    """
    if len(wait_steps_list) == 0:
        return {
            "wait_steps_mean": 0.0,
            "wait_steps_p95": 0.0,
            "wait_ms_mean": 0.0,
            "wait_ms_p95": 0.0,
        }
    s = sorted(wait_steps_list)
    mean_steps = sum(s) / len(s)
    p95_idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    p95_steps = float(s[p95_idx])
    return {
        "wait_steps_mean": round(mean_steps, 3),
        "wait_steps_p95": round(p95_steps, 3),
        "wait_ms_mean": round(mean_steps * step_ms, 1),
        "wait_ms_p95": round(p95_steps * step_ms, 1),
    }
