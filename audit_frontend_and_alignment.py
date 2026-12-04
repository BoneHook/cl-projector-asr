"""
v7 前置 3 分钟诊断脚本（零重训，直接用硬数据回答两个核心问题）：
1. 核验 FunASR paraformer-zh-streaming 编码器调用：
   - 检查 prepare_aishell.py 的 encoder(..., cache=cache, is_final=is_final) 是否触发 TypeError 回退到了无 cache 调用；
   - 对比 encoder.forward_chunk(...) 官方在线路径的每块输入步数、输出行数与 cache 更新情况。
2. 用 FunASR 官方 fa-zh（原始 WAV + 人工转写）核查 50 句的字级时间戳偏差：
   - 严格按实际输入块右边界时钟 (end_lfr_frame * 60 ms，末块按真实音频时长) 计算；
   - 统计 Δt = t_fa_end - t_energy_chunk_end > 0（提前监督）与 > 660ms（提前超一整块）的比例；
   - 对照已有 v6-30k D1 预测 (preds_test300_closed_loop_scorer_only.jsonl)，检验被提前监督的字替换率是否显著更高！
"""

import glob
import inspect
import json
import os
import sys
from typing import Dict, List, Tuple

import soundfile as sf
import torch

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))

from metrics import levenshtein_align, normalize_zh_text


def find_wav_map(aishell_dir: str) -> Dict[str, str]:
    wav_map = {}
    for p in glob.glob(os.path.join(aishell_dir, "wav", "**", "*.wav"), recursive=True):
        utt_id = os.path.splitext(os.path.basename(p))[0]
        wav_map[utt_id] = p
    return wav_map


def audit_streaming_encoder(wav_path: str, chunk_ms: int = 640):
    from funasr import AutoModel

    print("\n================ [1. 流式编码器前端核验] ================")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModel(model="paraformer-zh-streaming", hub="hf", device=device, disable_update=True)
    inner = m.model
    enc = inner.encoder
    frontend = m.kwargs["frontend"]

    print(f"Encoder class: {type(enc)}")
    print(f"encoder.forward signature:       {inspect.signature(enc.forward)}")
    if hasattr(enc, "forward_chunk"):
        print(f"encoder.forward_chunk signature: {inspect.signature(enc.forward_chunk)}")
    else:
        print("encoder.forward_chunk: NOT FOUND")

    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav_t = torch.from_numpy(wav)
    audio_ms = 1000.0 * wav_t.numel() / sr
    print(f"Test WAV: {os.path.basename(wav_path)} | sr={sr} | duration={audio_ms:.1f} ms")

    feats, feats_len = frontend(
        wav_t.unsqueeze(0).cpu(), torch.tensor([wav_t.numel()], dtype=torch.long), cache={}, is_final=True
    )
    feats = feats.to(device)
    total_frames = int(feats_len[0].item())
    frames_per_chunk = max(1, int(round(chunk_ms / 60.0)))
    print(f"LFR total_frames={total_frames} | frames_per_chunk={frames_per_chunk} (~{frames_per_chunk * 60} ms/chunk)")

    # (A) 测试我们当前 prepare_aishell.py 的调用路径是否触发 TypeError 回退！
    cache_a = {}
    fallback_triggered = 0
    chunk_shapes_a = []
    with torch.no_grad():
        for start in range(0, total_frames, frames_per_chunk):
            end = min(total_frames, start + frames_per_chunk)
            sub_f = feats[:, start:end, :]
            sub_len = torch.tensor([end - start], dtype=torch.long, device=device)
            is_final = (end >= total_frames)
            try:
                res = enc(sub_f, sub_len, cache=cache_a, is_final=is_final)
            except TypeError as e:
                fallback_triggered += 1
                if fallback_triggered == 1:
                    print(f"[WARNING] prepare_aishell.py 触发 TypeError 回退! 原因: {e}")
                res = enc(sub_f, sub_len)
            out = res[0] if isinstance(res, (tuple, list)) else res
            chunk_shapes_a.append((end - start, int(out.size(1)), len(cache_a)))

    print(f"当前路径 fallback 触发次数: {fallback_triggered}/{len(chunk_shapes_a)}")
    print(f"当前路径各块 (in_steps, out_rows, cache_keys): {chunk_shapes_a}")

    # (B) 测试官方 online forward_chunk 路径
    if hasattr(enc, "forward_chunk"):
        cache_b = {}
        try:
            inner.init_cache(cache_b, chunk_size=[0, 10, 5], encoder_chunk_look_back=4, decoder_chunk_look_back=1)
        except Exception as e:
            print(f"[Info] init_cache note: {e}")
        enc_cache = cache_b.get("encoder", {})
        chunk_shapes_b = []
        with torch.no_grad():
            for start in range(0, total_frames, frames_per_chunk):
                end = min(total_frames, start + frames_per_chunk)
                sub_f = feats[:, start:end, :]
                try:
                    out_b = enc.forward_chunk(sub_f, cache=enc_cache)
                    if isinstance(out_b, (tuple, list)):
                        out_b = out_b[0]
                    chunk_shapes_b.append((end - start, int(out_b.size(1)), len(enc_cache)))
                except Exception as e:
                    print(f"[Info] forward_chunk error at start={start}: {e}")
                    break
        print(f"官方 forward_chunk 各块 (in_steps, out_rows, enc_cache_keys): {chunk_shapes_b}")


def parse_fa_timestamps(fa_res) -> List[Tuple[str, float, float]]:
    """
    解析 FunASR fa-zh 返回的字级时间戳 -> List[(char, start_ms, end_ms)]
    兼容常见返回格式: [{'text': '...', 'timestamp': [[s, e], ...]}]
    """
    if not fa_res or not isinstance(fa_res, list):
        return []
    item = fa_res[0]
    ts = item.get("timestamp", [])
    txt = item.get("text", "")
    chars = [c for c in normalize_zh_text(txt)]
    if len(chars) != len(ts):
        # 若 text 是空格分隔的 token 列表
        toks = [normalize_zh_text(t) for t in txt.split() if normalize_zh_text(t)]
        if len(toks) == len(ts):
            chars = toks
        else:
            m = min(len(chars), len(ts))
            chars, ts = chars[:m], ts[:m]
    out = []
    for ch, pair in zip(chars, ts):
        out.append((ch, float(pair[0]), float(pair[1])))
    return out


def audit_fa_alignment(
    manifest_path: str,
    wav_map: Dict[str, str],
    d1_preds_path: str = "",
    n_samples: int = 50,
    chunk_ms: int = 640,
):
    from funasr import AutoModel

    print(f"\n================ [2. fa-zh 强制对齐核查 ({n_samples} 句)] ================")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fa_model = AutoModel(model="fa-zh", hub="hf", device=device, disable_update=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][:n_samples]

    d1_preds = {}
    if d1_preds_path and os.path.exists(d1_preds_path):
        with open(d1_preds_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    d1_preds[r["utt_id"]] = r

    frames_per_chunk = max(1, int(round(chunk_ms / 60.0)))  # 11 LFR 帧 = 660ms
    chunk_step_ms = frames_per_chunk * 60.0

    total_chars = 0
    premature_cnt = 0        # Δt > 0
    premature_1chunk = 0     # Δt > 660 ms
    deltas_all = []
    utt_worst = []

    # 对照 D1 预测：按 Δt > 0 vs Δt <= 0 分层统计替换率与删除率
    d1_stats = {
        "premature (dt>0)": {"n": 0, "M": 0, "S": 0, "D": 0},
        "premature (>1chunk)": {"n": 0, "M": 0, "S": 0, "D": 0},
        "causal (dt<=0)": {"n": 0, "M": 0, "S": 0, "D": 0},
    }

    skipped_missing_wav = 0
    skipped_mismatch = 0

    for r in rows:
        uid = r["utt_id"]
        if uid not in wav_map:
            skipped_missing_wav += 1
            continue
        wav_path = wav_map[uid]
        wav, sr = sf.read(wav_path, dtype="float32")
        audio_ms = 1000.0 * (wav.shape[0] / sr)
        ref = normalize_zh_text(r["text"])
        chunks = [normalize_zh_text(c) for c in r["chunk_texts"]]
        num_chunks = len(chunks)

        # 用空格分隔每个汉字喂给 fa-zh 做强制对齐
        spaced_text = " ".join(list(ref))
        try:
            fa_res = fa_model.generate(input=(wav_path, spaced_text), data_type=("sound", "text"))
        except Exception:
            fa_res = fa_model.generate(input=wav_path, text=spaced_text)

        aligned = parse_fa_timestamps(fa_res)
        if len(aligned) != len(ref):
            skipped_mismatch += 1
            continue

        # 计算每个参考字在原能量分块中的所属块右边界（严格按 660ms 步长，末块用真实音频时长）
        chunk_end_ms_list = [
            min((c_idx + 1) * chunk_step_ms, audio_ms) if c_idx < num_chunks - 1 else audio_ms
            for c_idx in range(num_chunks)
        ]
        char_chunk_idx = []
        for c_idx, c_txt in enumerate(chunks):
            for _ in c_txt:
                char_chunk_idx.append(c_idx)
        if len(char_chunk_idx) != len(ref):
            skipped_mismatch += 1
            continue

        # 可选：对齐已有 D1 预测，拿到每个参考字位置的 op (M / S / D)
        d1_ops = None
        if uid in d1_preds:
            hyp = normalize_zh_text(d1_preds[uid]["hyp"])
            _, path = levenshtein_align(ref, hyp)
            d1_ops = [op for op, r_idx, _ in path if r_idx >= 0]

        max_dt_utt = -1e9
        max_dt_info = ""
        for pos, (ch, st_ms, ed_ms) in enumerate(aligned):
            c_idx = char_chunk_idx[pos]
            energy_end_ms = chunk_end_ms_list[c_idx]
            dt = ed_ms - energy_end_ms  # > 0 表示 fa-zh 估计该字在原能量块结束后才说完（被提前监督！）
            deltas_all.append(dt)
            total_chars += 1
            if dt > 0:
                premature_cnt += 1
            if dt > chunk_step_ms:
                premature_1chunk += 1
            if dt > max_dt_utt:
                max_dt_utt = dt
                max_dt_info = f"第{pos+1}字「{ch}」fa_end={ed_ms:.0f}ms vs energy_chunk{c_idx}_end={energy_end_ms:.0f}ms (Δt=+{dt:.0f}ms)"

            if d1_ops is not None and pos < len(d1_ops):
                op = d1_ops[pos]
                bucket = "premature (dt>0)" if dt > 0 else "causal (dt<=0)"
                d1_stats[bucket]["n"] += 1
                if op in ("M", "S", "D"):
                    d1_stats[bucket][op] += 1
                if dt > chunk_step_ms:
                    d1_stats["premature (>1chunk)"]["n"] += 1
                    if op in ("M", "S", "D"):
                        d1_stats["premature (>1chunk)"][op] += 1

        utt_worst.append((max_dt_utt, uid, max_dt_info, r["text"]))

    if total_chars == 0:
        print(f"[ERROR] 0 chars aligned! missing_wav={skipped_missing_wav}, mismatch={skipped_mismatch}")
        return

    deltas_sorted = sorted(deltas_all)
    p50 = deltas_sorted[len(deltas_sorted) // 2]
    p90 = deltas_sorted[int(0.90 * len(deltas_sorted))]
    print(f"成功核对字数: {total_chars} (跳过 missing_wav={skipped_missing_wav}, len_mismatch={skipped_mismatch})")
    print(f"  提前监督 (Δt > 0 ms):       {premature_cnt}/{total_chars} ({100.0 * premature_cnt / total_chars:.2f}%)")
    print(f"  提前超一整块 (Δt > 660 ms): {premature_1chunk}/{total_chars} ({100.0 * premature_1chunk / total_chars:.2f}%)")
    print(f"  Δt 中位数 P50 = {p50:+.1f} ms | P90 = {p90:+.1f} ms")

    if d1_stats["premature (dt>0)"]["n"] > 0 or d1_stats["causal (dt<=0)"]["n"] > 0:
        print("\n[对照 v6-30k D1 实际预测：提前监督字 vs 正常因果字]")
        for k, v in d1_stats.items():
            n_k = v["n"]
            if n_k == 0:
                continue
            print(
                f"  {k:<20s} (n={n_k:4d}): "
                f"Match={100*v['M']/n_k:5.2f}% | Sub={100*v['S']/n_k:5.2f}% | Del={100*v['D']/n_k:5.2f}%"
            )

    utt_worst.sort(reverse=True)
    print("\n[偏差最大的 5 句（方便抽听核查）]")
    for dt_v, uid, info, txt in utt_worst[:5]:
        print(f"  {uid} | {info} | 原文: {txt}")


def main():
    aishell_dir = os.environ.get("AISHELL_DIR", "/content/data/data_aishell")
    clean_cache = os.environ.get("FIXED_CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3_fixed")
    d1_preds = os.environ.get(
        "D1_PREDS",
        "/content/drive/MyDrive/cl_projector_asr/checkpoints_v6_30000/preds_test300_closed_loop_scorer_only.jsonl",
    )

    wav_map = find_wav_map(aishell_dir)
    print(f"[Info] Found {len(wav_map)} wav files under {aishell_dir}")
    if len(wav_map) == 0:
        print("[ERROR] 未找到 WAV 文件！请先确保 AISHELL-1 已解压到 /content/data/data_aishell")
        sys.exit(1)

    # 1. 选一条 test 或 train 多块 WAV 核验流式编码器前端
    test_manifest = os.path.join(clean_cache, "test.jsonl")
    dev_manifest = os.path.join(clean_cache, "dev.jsonl")
    sample_wav = next(iter(wav_map.values()))
    with open(test_manifest, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wav_map:
                sample_wav = wav_map[r["utt_id"]]
                break

    audit_streaming_encoder(sample_wav, chunk_ms=640)

    # 2. 若 test WAV 在本地，直接核查 test 前 50 句（可直接关联 v6-30k D1 预测！），否则核查 dev/train
    with open(test_manifest, "r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f if line.strip()][:50]
    test_wav_hits = sum(1 for r in test_rows if r["utt_id"] in wav_map)

    if test_wav_hits >= 10:
        audit_fa_alignment(test_manifest, wav_map, d1_preds_path=d1_preds, n_samples=50, chunk_ms=640)
    else:
        print(f"[Info] test WAV 本地仅命中 {test_wav_hits} 条，改用 train.jsonl 前 50 句核查 fa-zh 偏差...")
        train_manifest = os.path.join(clean_cache, "train.jsonl")
        audit_fa_alignment(train_manifest, wav_map, d1_preds_path="", n_samples=50, chunk_ms=640)


if __name__ == "__main__":
    main()
