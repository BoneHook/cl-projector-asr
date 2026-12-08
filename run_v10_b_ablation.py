#!/usr/bin/env python3
"""
v10 核心收尾消融：B_stateful_5x (保留跨块历史) vs B_stateless_5x (每块清零历史)
- 仅需训练 1 组模型 (stateful_fixed_merge_no_history, T4 约 2.2 小时)，直接复用 cache_v8_30000.tar；
- 与已完成的 v10 30k 三组保持 100% 相同条件 (epochs=3, batch_size=8, grad_accum=1, seed=42, constant LR, downsample_rate=5)；
- 跑完自动按 All 1000 / Official-Fresh 500 / v7-Overlap 500 输出完整四行拆解表与配对 Bootstrap 95% CI：
  1. B_stateful_5x  − B_stateless_5x : 跨块 2 帧因果历史的纯净贡献
  2. B_stateless_5x − A_fixed_5x     : 两阶段 2x 卷积 + 块内保序注意力汇聚的贡献
  3. B_stateful_5x  − A_fixed_5x     : B 整套设计的总收益 (-1.273 pp, -184 字)
"""
import json
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from metrics import compute_streaming_metrics
from run_v10_30k_tight import (
    CACHE_DIR,
    CKPT_DIR,
    SPLIT_JSON,
    compute_a5_exact_rate,
    ensure_v8_cache,
    load_preds_map,
    paired_bootstrap_by_ids,
    run_train,
)


def print_4row_slice(slice_name: str, utt_ids, preds_by_mode):
    print("\n" + "=" * 128)
    print(f"SLICE: {slice_name} (N={len(utt_ids)} utts)")
    print(
        f"{'Config (v10 30k 4.87x Decomposition)':<34} | {'CER%':<6} | {'S/D/I (%)':<17} | {'S/D/I (cnt)':<16} | "
        f"{'Match':<6} | {'Bnd%':<6} | {'NonB%':<6} | {'Rate':<6}"
    )
    print("-" * 128)
    for label, key in [
        ("1. A_fixed_5x (stateless 1-stage)", "fixed"),
        ("2. B_stateless_5x (reset history)", "stateful_fixed_merge_no_history"),
        ("3. B_stateful_5x (keep history) *", "stateful_fixed_merge"),
        ("4. C_v3 (dynamic 0/1, tau=0.510)", "open_merge_matched"),
    ]:
        if key not in preds_by_mode:
            continue
        rmap = preds_by_mode[key]
        m = compute_streaming_metrics([rmap[u]["chunk_texts"] for u in utt_ids], [rmap[u]["hyp"] for u in utt_ids])
        matched = m["total_ref_chars"] - m["sub_cnt"] - m["del_cnt"]
        rates = [float(rmap[u].get("token_rate", 0.0)) for u in utt_ids]
        mean_rate = sum(rates) / max(len(rates), 1)
        sdi_r = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        print(
            f"{label:<34} | {m['cer']:<6.2f} | {sdi_r:<17} | {sdi_c:<16} | "
            f"{matched:<6} | {m['boundary_cer']:<6.2f} | {m['non_boundary_cer']:<6.2f} | {mean_rate:<6.4f}"
        )

    print(f"\n[Paired Bootstrap 95% CI on {slice_name}]")
    for cmp_name, ma, mb in [
        ("PRIMARY (History): B_stateful - B_stateless", "stateful_fixed_merge", "stateful_fixed_merge_no_history"),
        ("2-Stage+Pool:      B_stateless - A_fixed_5x", "stateful_fixed_merge_no_history", "fixed"),
        ("Total (B vs A):    B_stateful  - A_fixed_5x", "stateful_fixed_merge", "fixed"),
        ("Dynamic (C vs B):  C_v3        - B_stateful", "open_merge_matched", "stateful_fixed_merge"),
    ]:
        if ma in preds_by_mode and mb in preds_by_mode:
            delta, lo, hi, ediff, tot_n = paired_bootstrap_by_ids(preds_by_mode[ma], preds_by_mode[mb], utt_ids)
            print(f"  {cmp_name:<45} diff={delta:+.3f} pp ({ediff:+d} / {tot_n} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    # 默认严格对齐 v10 已跑完三组的训练超参 (epochs=3, batch_size=8, grad_accum=1)
    os.environ.setdefault("EPOCHS", "3")
    os.environ.setdefault("BATCH_SIZE", "8")
    os.environ.setdefault("GRAD_ACCUM", "1")
    import run_v10_30k_tight as v10
    v10.EPOCHS = int(os.environ["EPOCHS"])
    v10.BATCH_SIZE = int(os.environ["BATCH_SIZE"])
    v10.GRAD_ACCUM = int(os.environ["GRAD_ACCUM"])

    ensure_v8_cache()
    assert SPLIT_JSON.exists(), f"Missing frozen split file: {SPLIT_JSON}"
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fresh_set = set(split_data["test_fresh_ids"])
    overlap_set = set(split_data["test_overlap_ids"])
    frozen_all_set = fresh_set | overlap_set

    a5_dev300_rate = compute_a5_exact_rate(CACHE_DIR / "dev.jsonl")
    res_b0, t_b0 = run_train(
        "stateful_fixed_merge_no_history",
        downsample_rate=5,
        target_rate=a5_dev300_rate,
        frozen_test_ids=frozen_all_set,
    )
    print(
        f"\n[Done] B_stateless_5x Test1000 CER={res_b0['test']['cer']:.3f}% | "
        f"Rate={res_b0['test']['avg_token_rate']:.4f} | GPU Hr={t_b0/3600.0:.2f}"
    )

    preds_by_mode = {}
    for key, fname in [
        ("fixed", "preds_fixed.jsonl"),
        ("stateful_fixed_merge_no_history", "preds_stateful_fixed_merge_no_history.jsonl"),
        ("stateful_fixed_merge", "preds_stateful_fixed_merge.jsonl"),
        ("open_merge_matched", "preds_open_merge_matched_a5.jsonl"),
    ]:
        p = CKPT_DIR / fname
        if p.exists():
            pm = load_preds_map(p)
            assert set(pm.keys()) == frozen_all_set, f"[{key}] Roster mismatch!"
            preds_by_mode[key] = pm

    print_4row_slice("Test-1000 (All)", sorted(frozen_all_set), preds_by_mode)
    print_4row_slice("Test-Official-Fresh (500 Unseen Official AISHELL-1 Test Utts)", sorted(fresh_set), preds_by_mode)
    print_4row_slice("Test-v7-Overlap (500 Same Utts as v7/v9)", sorted(overlap_set), preds_by_mode)


if __name__ == "__main__":
    main()
