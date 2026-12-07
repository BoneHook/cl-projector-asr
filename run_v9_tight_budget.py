#!/usr/bin/env python3
"""
v9 6k 紧预算对照实验套件（target_rate=0.2200，保留 G_max=4，零数据重提）：
1. 复用已核验 cache_v7_6000/fa_zh（6,000 train / 300 dev / 500 test，[0,10,5] 真流式 + fa-zh 对齐）；
2. 训练前先从 6k Train/Dev/Test 真实块长 T_c 精确计算并打印：
   - A_fixed_5x 理论实测率: sum_c ceil(T_c / 5) / sum_c T_c
   - G_max=4 结构下限:     sum_c ceil(T_c / 8) / sum_c T_c
   - 固定两步基线率:       sum_c ceil(ceil(T_c / 2) / 2) / sum_c T_c
3. 同条件跑三组（epochs=5, lr_schedule=constant, seed=42）：
   - A_fixed_5x (downsample_rate=5，固定步长参考，如实报告实测率与 180/180ms 等待)
   - C_v3       (open_merge, target_rate=0.2200，真实流式 Dev50 核验阈值)
   - D1_v3      (closed_loop_scorer_only, target_rate=0.2200，真实流式 Dev50 核验阈值)
4. 自动输出：
   - Test500 主表（含 S/D/I 率与计数、grp_1/2/3/4 分布、实测 Rate、Wait Mean/P95、RTF）+ 主比较 D1_v3 − C_v3 配对 Bootstrap 95% CI；
   - C_v3 vs D1_v3 有序 group_sizes 比对；
   - 冻结 D1_v3 权重 + v9 实际选中阈值 τ，在真实自回归流式解码下对照【真实历史反馈 vs 置零反馈】：
     直接报告非强制边界翻转数、变界句数、两次实际 Token 总数与率、以及 CER / S / D / I 变化！
"""
import json
import os
import random
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from metrics import compute_streaming_metrics, levenshtein_align, normalize_zh_text

CACHE_ROOT = Path(os.environ.get("CACHE_ROOT", "/content/data/cache_v7_6000"))
FA_DIR = CACHE_ROOT / "fa_zh"
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/cl_projector_asr"))
SYNC_TAR = DRIVE_ROOT / "cache_v7_6000.tar"
CKPT_DIR = DRIVE_ROOT / "checkpoints_v9_tight_6000"

TARGET_RATE = float(os.environ.get("TARGET_RATE", "0.2200"))
LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
EPOCHS = int(os.environ.get("EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
LR_SCHEDULE = os.environ.get("LR_SCHEDULE", "constant")
MAX_TEST = int(os.environ.get("MAX_TEST", "500"))
SEED = 42


def ensure_v7_cache():
    if (FA_DIR / "train.jsonl").exists() and (FA_DIR / "test.jsonl").exists():
        print(f"[Cache] Found existing {FA_DIR}, skipping restore!")
        return
    if not SYNC_TAR.exists():
        raise FileNotFoundError(f"未找到 {FA_DIR} 或备份 {SYNC_TAR}！")
    print(f"[Resume] Inspecting & restoring {SYNC_TAR} ...")
    with tarfile.open(SYNC_TAR, "r") as tf:
        names = tf.getnames()
        has_top = any(n.startswith(CACHE_ROOT.name + "/") or n == CACHE_ROOT.name for n in names[:20])
        dest = CACHE_ROOT.parent if has_top else CACHE_ROOT
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[Resume] Extracting {SYNC_TAR} -> {dest} (has_top={has_top}) ...")
        tf.extractall(dest)
    assert (FA_DIR / "train.jsonl").exists() and (FA_DIR / "test.jsonl").exists(), (
        f"Restore did not produce {FA_DIR}/train.jsonl & test.jsonl!"
    )
    print(f"[Resume] Cache ready at {FA_DIR}!")


def inspect_6k_budget_bounds():
    """训练前先用 6k Train / Dev / Test 真实块长 T_c 精确计算 A_fixed_5x 实测率与 G_max=4 结构下限"""
    print("\n" + "=" * 100)
    print(f"[Pre-Check] Empirical Rate Bounds on 6k Cache ({FA_DIR}) vs TARGET_RATE={TARGET_RATE:.4f}")
    print("=" * 100)
    for sp in ("train", "dev", "test"):
        mf = FA_DIR / f"{sp}.jsonl"
        recs = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]
        tot_frames = 0
        tok_a5 = 0
        tok_g4_min = 0
        tok_fixed2 = 0
        # 训练集抽前 1000 条快速估算即可；Dev/Test 全量精确计算
        scan = recs[:1000] if sp == "train" else recs
        for r in scan:
            chunks = torch.load(r["feat_path"], map_location="cpu", weights_only=False)
            for ch in chunks:
                T_c = int(ch.size(0))
                if T_c == 0:
                    continue
                M_c = (T_c + 1) // 2
                tot_frames += T_c
                tok_a5 += (T_c + 4) // 5         # ceil(T_c / 5)
                tok_g4_min += (T_c + 7) // 8     # ceil(T_c / 8) == ceil(M_c / 4)
                tok_fixed2 += (M_c + 1) // 2     # fixed-2-step + chunk-end flush
        r_a5 = tok_a5 / tot_frames
        r_g4 = tok_g4_min / tot_frames
        r_f2 = tok_fixed2 / tot_frames
        tag = f"{sp} (n={len(scan)}/{len(recs)})"
        print(
            f"  {tag:<22} | A_fixed_5x={r_a5:.4f} ({1/r_a5:.2f}x) | "
            f"G_max=4 floor={r_g4:.4f} ({1/r_g4:.2f}x) | fixed2={r_f2:.4f} ({1/r_f2:.2f}x)"
        )
        assert TARGET_RATE > r_g4 + 0.005, (
            f"TARGET_RATE={TARGET_RATE:.4f} too close to/below G_max=4 floor {r_g4:.4f} on {sp}!"
        )
        assert TARGET_RATE < r_f2 - 0.03, (
            f"TARGET_RATE={TARGET_RATE:.4f} not clearly below fixed-2-step rate {r_f2:.4f} on {sp}!"
        )


def run_train(mode: str, downsample_rate: int, target_rate: float) -> Tuple[Dict, float]:
    res_file = CKPT_DIR / f"results_{mode}.json"
    time_file = CKPT_DIR / f"timing_{mode}.json"
    if res_file.exists():
        print(f"[Skip] Already completed: {res_file}")
        res = json.loads(res_file.read_text(encoding="utf-8"))
        elapsed = json.loads(time_file.read_text(encoding="utf-8"))["elapsed_sec"] if time_file.exists() else 0.0
        return res, elapsed

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_DIR / "src" / "train_eval.py"),
        "--cache_dir", str(FA_DIR),
        "--save_dir", str(CKPT_DIR),
        "--llm_name", LLM_NAME,
        "--mode", mode,
        "--d_proj", "512",
        "--downsample_rate", str(downsample_rate),
        "--target_rate", f"{target_rate:.4f}",
        "--budget_lambda", "10.0",
        "--feedback_dropout", "0.30",
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH_SIZE),
        "--grad_accum", str(GRAD_ACCUM),
        "--lr_proj", "1e-3",
        "--lr_lora", "2e-4",
        "--lr_schedule", LR_SCHEDULE,
        "--max_eval_samples", str(MAX_TEST),
    ]
    print("\n[RUN]", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    elapsed = time.time() - t0
    time_file.write_text(
        json.dumps({"mode": mode, "elapsed_sec": round(elapsed, 1), "elapsed_hr": round(elapsed / 3600.0, 2)}, indent=2),
        encoding="utf-8",
    )
    return json.loads(res_file.read_text(encoding="utf-8")), elapsed


def load_preds_map(p: Path) -> Dict[str, Dict]:
    return {
        r["utt_id"]: r
        for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    }


def paired_bootstrap_by_ids(
    rows_a: Dict[str, Dict], rows_b: Dict[str, Dict], utt_ids: List[str], n_boot: int = 5000, seed: int = 42
) -> Tuple[float, float, float, int, int]:
    pairs = []
    tot_ea = tot_eb = tot_n = 0
    for u in utt_ids:
        ref_n = normalize_zh_text(rows_a[u]["ref"])
        assert ref_n == normalize_zh_text(rows_b[u]["ref"])
        if not ref_n:
            continue
        ea, _ = levenshtein_align(ref_n, normalize_zh_text(rows_a[u]["hyp"]))
        eb, _ = levenshtein_align(ref_n, normalize_zh_text(rows_b[u]["hyp"]))
        pairs.append((len(ref_n), ea - eb))
        tot_ea += ea
        tot_eb += eb
        tot_n += len(ref_n)
    delta_pp = 100.0 * (tot_ea - tot_eb) / max(tot_n, 1)
    rng = random.Random(seed)
    k = len(pairs)
    ests = []
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=k)
        ests.append(100.0 * sum(d for _, d in sample) / max(sum(n for n, _ in sample), 1))
    ests.sort()
    return delta_pp, ests[int(0.025 * n_boot) - 1], ests[int(0.975 * n_boot) - 1], (tot_ea - tot_eb), tot_n


def _gs_to_mask(gs: List[int]) -> List[int]:
    m = []
    for g in gs:
        m.extend([0] * (g - 1) + [1])
    return m


@torch.no_grad()
def run_d1_counterfactual(d1_tau: float, n_eval: int = 50):
    """
    核心判别检验：冻结同一份 D1_v3 权重 + v9 实际选中的阈值 d1_tau，
    在真实自回归流式解码下对比【真实历史反馈 vs 置零反馈】：
      - 非强制内部边界翻转数 / 比例
      - 边界改变的句子数
      - 两次实际使用的 Token 总数与实测发射率
      - CER 及 S / D / I 变化
    """
    print("\n" + "=" * 108)
    print(f"[COUNTERFACTUAL] Frozen D1_v3 (v9 tau={d1_tau:.2f}) on Real-Streaming Dev{n_eval}: True FB vs Zero FB")
    print("=" * 108)

    from streaming_asr_model import StreamingSpeechLLM
    from train_eval import CachedChunkDataset, get_precision_config, load_checkpoint, load_llm_with_lora

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(LLM_NAME, amp_dtype=amp_dtype, use_4bit=False)
    dev_ds = CachedChunkDataset(str(FA_DIR / "dev.jsonl"), tokenizer)
    d_enc = dev_ds[0]["d_enc"]

    model = StreamingSpeechLLM(
        llm=llm, d_enc=d_enc, d_proj=512,
        eoc_token_id=eoc_id, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        projector_mode="closed_loop_scorer_only", downsample_rate=4,
        target_rate=TARGET_RATE, budget_lambda=10.0, feedback_dropout=0.0,
    )
    device = next(model.llm.parameters()).device
    model.projector.to(device=device, dtype=torch.float32)
    load_checkpoint(model, str(CKPT_DIR / "closed_loop_scorer_only"), tag="best", device=device)
    model.eval()

    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False),
        dtype=torch.long,
    )
    n = min(len(dev_ds), n_eval)
    proj = model.projector

    def run_pass(zero_fb: bool):
        orig_fc = proj.forward_chunk
        if zero_fb:
            def wrapped_fc(h_chunk, llm_fb, state, chunk_lens=None, is_final=False, emit_threshold=0.5):
                z_fb = torch.zeros_like(llm_fb) if llm_fb is not None else None
                return orig_fc(h_chunk, z_fb, state, chunk_lens=chunk_lens, is_final=is_final, emit_threshold=emit_threshold)
            proj.forward_chunk = wrapped_fc
        try:
            refs, hyps, gseqs, chunk_end_masks = [], [], [], []
            tot_frames = tot_tokens = 0
            for idx in range(n):
                item = dev_ds[idx]
                res = model.generate_streaming(
                    prompt_ids=prompt_ids,
                    encoder_chunks=item["encoder_chunks"],
                    max_new_tokens_per_chunk=8,
                    emit_threshold=d1_tau,
                )
                refs.append(item["chunk_texts_str"])
                hyps.append(tokenizer.decode(res["generated_ids"], skip_special_tokens=True))
                gseqs.append(res["group_sizes"])
                tot_frames += res["total_frames"]
                tot_tokens += res["total_emitted_tokens"]
                ce_m = []
                for ch in item["encoder_chunks"]:
                    M_c = (int(ch.size(0)) + 1) // 2
                    if M_c > 0:
                        ce_m.extend([False] * (M_c - 1) + [True])
                chunk_end_masks.append(ce_m)
            m = compute_streaming_metrics(refs, hyps)
            return m, gseqs, chunk_end_masks, tot_tokens, tot_frames
        finally:
            proj.forward_chunk = orig_fc

    m_t, g_t, ce_t, tok_t, fr_t = run_pass(zero_fb=False)
    m_z, g_z, _, tok_z, fr_z = run_pass(zero_fb=True)

    changed_utts = sum(a != b for a, b in zip(g_t, g_z))
    non_forced_flips = 0
    non_forced_total = 0
    for gt, gz, cem in zip(g_t, g_z, ce_t):
        mt, mz = _gs_to_mask(gt), _gs_to_mask(gz)
        if len(mt) == len(mz) == len(cem):
            for a, b, is_end in zip(mt, mz, cem):
                if not is_end:
                    non_forced_total += 1
                    if a != b:
                        non_forced_flips += 1

    print(f"  Changed utterances (group_sizes)     : {changed_utts} / {n} ({100.0 * changed_utts / n:.1f}%)")
    print(f"  Non-chunk-end boundary flips (T vs Z): {non_forced_flips} / {non_forced_total} ({100.0 * non_forced_flips / max(non_forced_total, 1):.2f}%)")
    print(f"  Tokens used (True FB)                : {tok_t} / {fr_t} frames (rate={tok_t / fr_t:.4f})")
    print(f"  Tokens used (Zero FB)                : {tok_z} / {fr_z} frames (rate={tok_z / fr_z:.4f}, delta={tok_t - tok_z:+d} tokens)")
    print(f"  True FB Dev{n} : CER={m_t['cer']:.3f}% | S={m_t['sub_cnt']} D={m_t['del_cnt']} I={m_t['ins_cnt']}")
    print(f"  Zero FB Dev{n} : CER={m_z['cer']:.3f}% | S={m_z['sub_cnt']} D={m_z['del_cnt']} I={m_z['ins_cnt']}")
    print(f"  Delta (T - Z)  : dCER={m_t['cer'] - m_z['cer']:+.3f} pp | dS={m_t['sub_cnt'] - m_z['sub_cnt']:+d} dD={m_t['del_cnt'] - m_z['del_cnt']:+d} dI={m_t['ins_cnt'] - m_z['ins_cnt']:+d}")


def main():
    ensure_v7_cache()
    inspect_6k_budget_bounds()

    # 1. A_fixed_5x (固定步长 5x 参考，如实报告实测率与 180/180ms 等待)
    res_a5, t_a5 = run_train("fixed", downsample_rate=5, target_rate=TARGET_RATE)
    # 2. C_v3 (开环动态合并, target_rate=0.2200)
    res_c, t_c = run_train("open_merge", downsample_rate=4, target_rate=TARGET_RATE)
    # 3. D1_v3 (闭环语义打分, target_rate=0.2200)
    res_d1, t_d1 = run_train("closed_loop_scorer_only", downsample_rate=4, target_rate=TARGET_RATE)

    print("\n" + "=" * 132)
    print(
        f"{'Config (v9 6k Tight Budget Test500)':<32} | {'Dev50':<6} | {'Test%':<6} | {'S/D/I (%)':<16} | "
        f"{'Bnd%':<6} | {'Rate(D/T)':<13} | {'Tau':<4} | {'Wait(ms)':<9} | {'Grp 1/2/3/4 (%)':<20} | {'Hr':<4}"
    )
    print("-" * 132)
    for name, r, sec in [
        ("1. A_fixed_5x (ref)", res_a5, t_a5),
        (f"2. C_v3 (tgt={TARGET_RATE:.2f})", res_c, t_c),
        (f"3. D1_v3 (tgt={TARGET_RATE:.2f})", res_d1, t_d1),
    ]:
        t = r["test"]
        d = r["dev50"]
        sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
        rates = f"{d['avg_token_rate']:.4f}/{t['avg_token_rate']:.4f}"
        wait = f"{t['wait_ms_mean']:.0f}/{t['wait_ms_p95']:.0f}"
        grps = f"{t['grp_1_pct']:.1f}/{t['grp_2_pct']:.1f}/{t['grp_3_pct']:.1f}/{t['grp_4_pct']:.1f}"
        print(
            f"{name:<32} | {d['cer']:<6.2f} | {t['cer']:<6.2f} | {sdi:<16} | {t['boundary_cer']:<6.2f} | "
            f"{rates:<13} | {t['emit_threshold']:<4.2f} | {wait:<9} | {grps:<20} | {sec/3600.0:<4.2f}"
        )

    # 严格按 utt_id 核齐 Test500 并输出主比较 D1_v3 - C_v3 配对 Bootstrap 95% CI
    pmap = {
        "fixed": load_preds_map(CKPT_DIR / "preds_fixed.jsonl"),
        "open_merge": load_preds_map(CKPT_DIR / "preds_open_merge.jsonl"),
        "closed_loop_scorer_only": load_preds_map(CKPT_DIR / "preds_closed_loop_scorer_only.jsonl"),
    }
    ids = sorted(set(pmap["fixed"]) & set(pmap["open_merge"]) & set(pmap["closed_loop_scorer_only"]))
    assert len(ids) == len(pmap["fixed"]) == len(pmap["open_merge"]) == len(pmap["closed_loop_scorer_only"])

    print(f"\n[Paired Bootstrap 95% CI on Test{len(ids)} (Primary: D1_v3 - C_v3)]")
    for cmp_name, ma, mb in [
        ("PRIMARY: D1_v3 - C_v3", "closed_loop_scorer_only", "open_merge"),
        ("D1_v3 - A_fixed_5x",    "closed_loop_scorer_only", "fixed"),
        ("C_v3  - A_fixed_5x",    "open_merge",              "fixed"),
    ]:
        delta, lo, hi, ediff, tot_n = paired_bootstrap_by_ids(pmap[ma], pmap[mb], ids)
        print(f"  {cmp_name:<24} diff={delta:+.3f} pp ({ediff:+d} / {tot_n} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")

    # 有序 group_sizes 比对 (C_v3 vs D1_v3)
    same_u = sum(pmap["open_merge"][u]["group_sizes"] == pmap["closed_loop_scorer_only"][u]["group_sizes"] for u in ids)
    c_hist = Counter(g for u in ids for g in pmap["open_merge"][u]["group_sizes"])
    d_hist = Counter(g for u in ids for g in pmap["closed_loop_scorer_only"][u]["group_sizes"])
    print(f"\n[Ordered Boundaries C_v3 vs D1_v3 on Test{len(ids)}]")
    print(f"  Identical ordered group_sizes: {same_u} / {len(ids)} ({100.0 * same_u / len(ids):.2f}%)")
    print(f"  Group hist C_v3 : {dict(sorted(c_hist.items()))}")
    print(f"  Group hist D1_v3: {dict(sorted(d_hist.items()))}")

    # 自动读取 v9 D1 实际选中的阈值，运行同权重反事实干预（真实自回归流式解码）
    d1_tau = float(res_d1["test"]["emit_threshold"])
    run_d1_counterfactual(d1_tau=d1_tau, n_eval=50)


if __name__ == "__main__":
    main()
