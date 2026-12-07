#!/usr/bin/env python3
"""
v10 30,000 条高压缩主实验套件（路线 A：零数据重提，直接复用已核验 cache_v8_30000.tar）：
1. 严格复用冻结名单 split_v8_30000.json（Train 30,000 / Dev 300 / Test 1,000 = Official-Fresh 500 + v7-Overlap 500）；
2. 同条件（epochs=4, lr_schedule=constant, seed=42, G_max=4）训练并评测三组：
   - 1. A_fixed_5x    : 无状态 5x 固定步长卷积基线 (rate ≈ 0.2055, Wait=180/180ms)
   - 2. B_stateful_5x : 与 C 共用 StatefulCausalConv2x 跨块因果历史 + 相同组内汇聚，
                        每块严格按 A_fixed_5x 的 Token 数将 M_c 步尽量均分（如 10帧->[3,2]、6帧->[2,1]，逐块 Token 数 100% 对齐 A！）
   - 3. C_v3          : 纯声学动态合并（沿用 6k 验证过的 target_rate=0.2200 训练配方），
                        训练后用全量 30k Dev300 以 0.005 步长精细校准阈值 tau* 严格对齐 A/B 的 Dev300 实测率，冻结后评 Test1000！
3. 按 All 1000 / Test-Official-Fresh 500 / Test-v7-Overlap 500 三切片分别输出完整主表与配对 Bootstrap 95% CI，
   重点报告两个主比较：
   - PRIMARY 1: C_v3(matched) − A_fixed_5x（整套方案同预算收益）
   - PRIMARY 2: C_v3(matched) − B_stateful_5x（同跨块卷积底座下，内容感知动态切分相对固定块长切分的净收益）
"""
import json
import os
import random
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from metrics import compute_streaming_metrics, levenshtein_align, normalize_zh_text

CACHE_DIR = Path(os.environ.get("CACHE_DIR", "/content/data/cache_v8_30000"))
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/cl_projector_asr"))
SYNC_TAR = DRIVE_ROOT / "cache_v8_30000.tar"
SPLIT_JSON = DRIVE_ROOT / "split_v8_30000.json"
CKPT_DIR = DRIVE_ROOT / "checkpoints_v10_30k_tight"

LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
EPOCHS = int(os.environ.get("EPOCHS", "4"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
LR_SCHEDULE = os.environ.get("LR_SCHEDULE", "constant")
C_TRAIN_TARGET_RATE = float(os.environ.get("C_TRAIN_TARGET_RATE", "0.2200"))
SEED = 42


def ensure_v8_cache():
    if (CACHE_DIR / "train.jsonl").exists() and (CACHE_DIR / "dev.jsonl").exists() and (CACHE_DIR / "test.jsonl").exists():
        print(f"[Cache] Found existing {CACHE_DIR}, skipping restore!")
        return
    if not SYNC_TAR.exists():
        raise FileNotFoundError(f"未找到 {CACHE_DIR} 或备份 {SYNC_TAR}！")
    print(f"[Resume] Restoring {SYNC_TAR} -> {CACHE_DIR.parent} ...")
    CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(SYNC_TAR, "r") as tf:
        tf.extractall(CACHE_DIR.parent)
    assert (CACHE_DIR / "train.jsonl").exists() and (CACHE_DIR / "test.jsonl").exists(), (
        f"Restore failed to produce manifests under {CACHE_DIR}!"
    )
    print(f"[Resume] Cache ready at {CACHE_DIR}!")


def load_preds_map(p: Path) -> Dict[str, Dict]:
    return {
        r["utt_id"]: r
        for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    }


def compute_a5_exact_rate(jsonl_path: Path) -> float:
    tot_f = tot_t = 0
    for l in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        chunks = torch.load(r["feat_path"], map_location="cpu", weights_only=False)
        for ch in chunks:
            T_c = int(ch.size(0))
            if T_c > 0:
                tot_f += T_c
                tot_t += (T_c + 4) // 5
    return tot_t / max(tot_f, 1)


def run_train(mode: str, downsample_rate: int, target_rate: float, frozen_test_ids: Set[str]) -> Tuple[Dict, float]:
    res_file = CKPT_DIR / f"results_{mode}.json"
    pred_file = CKPT_DIR / f"preds_{mode}.jsonl"
    time_file = CKPT_DIR / f"timing_{mode}.json"
    if res_file.exists():
        if not pred_file.exists():
            raise RuntimeError(f"[Stale Result] {res_file} exists but {pred_file} is missing!")
        pred_ids = set(load_preds_map(pred_file).keys())
        if pred_ids != frozen_test_ids:
            raise RuntimeError(f"[Roster Mismatch] {pred_file} ({len(pred_ids)}) != frozen ({len(frozen_test_ids)})!")
        print(f"[Skip] Already completed & verified ({len(pred_ids)} utts): {res_file}")
        res = json.loads(res_file.read_text(encoding="utf-8"))
        elapsed = json.loads(time_file.read_text(encoding="utf-8"))["elapsed_sec"] if time_file.exists() else 0.0
        return res, elapsed

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_DIR / "src" / "train_eval.py"),
        "--cache_dir", str(CACHE_DIR),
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
        "--max_eval_samples", str(len(frozen_test_ids)),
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


@torch.no_grad()
def fine_calibrate_and_eval_c_matched(target_dev300_rate: float, frozen_test_ids: Set[str]) -> Dict:
    """用全量 30k Dev300 以 0.005 步长精细校准冻结 C_v3 阈值 tau*，冻结后评 Test1000"""
    res_out = CKPT_DIR / "results_open_merge_matched_a5.json"
    preds_out = CKPT_DIR / "preds_open_merge_matched_a5.jsonl"
    if res_out.exists() and preds_out.exists():
        pids = set(load_preds_map(preds_out).keys())
        if pids == frozen_test_ids:
            print(f"[Skip] Already completed & verified C_v3 matched eval ({len(pids)} utts): {res_out}")
            return json.loads(res_out.read_text(encoding="utf-8"))

    from streaming_asr_model import StreamingSpeechLLM
    from train_eval import CachedChunkDataset, evaluate_streaming, get_precision_config, load_checkpoint, load_llm_with_lora

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(LLM_NAME, amp_dtype=amp_dtype, use_4bit=False)
    dev_ds = CachedChunkDataset(str(CACHE_DIR / "dev.jsonl"), tokenizer)
    test_ds = CachedChunkDataset(str(CACHE_DIR / "test.jsonl"), tokenizer)
    d_enc = dev_ds[0]["d_enc"]

    model = StreamingSpeechLLM(
        llm=llm, d_enc=d_enc, d_proj=512,
        eoc_token_id=eoc_id, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        projector_mode="open_merge", downsample_rate=4, target_rate=C_TRAIN_TARGET_RATE, budget_lambda=10.0,
    )
    device = next(model.llm.parameters()).device
    model.projector.to(device=device, dtype=torch.float32)
    load_checkpoint(model, str(CKPT_DIR / "open_merge"), tag="best", device=device)
    model.eval()

    proj = model.projector
    dtype = next(proj.parameters()).dtype
    grid = [round(0.45 + 0.005 * k, 3) for k in range(41)]  # 0.450 .. 0.650
    best_tau, best_rate, best_gap = 0.50, 0.0, 999.0
    print(f"\n[Fine Calib] Scanning {len(grid)} thresholds on ALL Dev{len(dev_ds)} vs A5/B5 Dev300 rate={target_dev300_rate:.4f}:")
    for tau in grid:
        tot_f = tot_t = 0
        for i in range(len(dev_ds)):
            state = proj.init_state(1, device=device, dtype=dtype)
            chunks = dev_ds[i]["encoder_chunks"]
            for c, h_c in enumerate(chunks):
                h_c = h_c.to(device=device, dtype=dtype)
                tot_f += h_c.size(0)
                emitted, _, state, _ = proj.forward_chunk(
                    h_c.unsqueeze(0), llm_fb=None, state=state,
                    is_final=(c == len(chunks) - 1), emit_threshold=tau,
                )
                tot_t += emitted[0].size(0)
        rate = tot_t / max(tot_f, 1)
        gap = abs(rate - target_dev300_rate)
        if gap < best_gap:
            best_gap, best_tau, best_rate = gap, tau, rate
            print(f"  [New Best] tau={tau:.3f} -> Dev{len(dev_ds)} rate={rate:.4f} (gap={gap:.4f})")

    print(f"[Fine Calib] Frozen tau*={best_tau:.3f} (Dev{len(dev_ds)} rate={best_rate:.4f}, target={target_dev300_rate:.4f}, gap={best_gap:.4f})")

    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False), dtype=torch.long
    )
    test_m = evaluate_streaming(
        model, test_ds, tokenizer, prompt_ids,
        max_eval_samples=len(frozen_test_ids), emit_threshold=best_tau, save_preds_path=str(preds_out),
    )
    test_m["emit_threshold"] = best_tau
    test_m["dev300_rate"] = round(best_rate, 4)

    payload = {
        "tau_star": best_tau,
        "dev300_target": round(target_dev300_rate, 4),
        "dev300_rate": round(best_rate, 4),
        "test": test_m,
    }
    res_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def paired_bootstrap_by_ids(
    rows_a: Dict[str, Dict], rows_b: Dict[str, Dict], utt_ids: List[str], n_boot: int = 5000, seed: int = 42
) -> Tuple[float, float, float, int, int]:
    pairs = []
    tot_ea = tot_eb = tot_n = 0
    for u in utt_ids:
        ref_n = normalize_zh_text(rows_a[u]["ref"])
        assert ref_n == normalize_zh_text(rows_b[u]["ref"]), f"Ref mismatch on {u}"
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


def eval_slice_summary(slice_name: str, utt_ids: List[str], preds_by_mode: Dict[str, Dict[str, Dict]]):
    print("\n" + "=" * 128)
    print(f"SLICE: {slice_name} (N={len(utt_ids)} utts)")
    print(
        f"{'Config (v10 30k Tight ~4.9x)':<28} | {'CER%':<6} | {'S/D/I (%)':<17} | {'S/D/I (cnt)':<16} | "
        f"{'Match':<6} | {'Bnd%':<6} | {'NonB%':<6} | {'Rate':<6} | {'Wait(ms)':<9}"
    )
    print("-" * 128)
    for label, key in [
        ("1. A_fixed_5x (stateless)", "fixed"),
        ("2. B_stateful_5x (even)", "stateful_fixed_merge"),
        ("3. C_v3 (matched tau*)", "open_merge_matched"),
    ]:
        rmap = preds_by_mode[key]
        m = compute_streaming_metrics([rmap[u]["chunk_texts"] for u in utt_ids], [rmap[u]["hyp"] for u in utt_ids])
        matched = m["total_ref_chars"] - m["sub_cnt"] - m["del_cnt"]

        all_w, rates = [], []
        for u in utt_ids:
            all_w.extend(rmap[u].get("wait_steps", []))
            rates.append(float(rmap[u].get("token_rate", 0.0)))
        mean_rate = sum(rates) / max(len(rates), 1)
        sw = sorted(all_w)
        w_str = f"{sum(sw)/len(sw)*120.0:.0f}/{sw[min(len(sw)-1, int(0.95*len(sw)))]*120.0:.0f}" if sw else "N/A"
        sdi_r = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        print(
            f"{label:<28} | {m['cer']:<6.2f} | {sdi_r:<17} | {sdi_c:<16} | "
            f"{matched:<6} | {m['boundary_cer']:<6.2f} | {m['non_boundary_cer']:<6.2f} | "
            f"{mean_rate:<6.4f} | {w_str:<9}"
        )

    print(f"\n[Paired Bootstrap 95% CI on {slice_name}]")
    for cmp_name, ma, mb in [
        ("PRIMARY 1: C_v3 - A_fixed_5x", "open_merge_matched", "fixed"),
        ("PRIMARY 2: C_v3 - B_stateful", "open_merge_matched", "stateful_fixed_merge"),
        ("Ref: B_stateful - A_fixed_5x", "stateful_fixed_merge", "fixed"),
    ]:
        delta, lo, hi, ediff, tot_n = paired_bootstrap_by_ids(preds_by_mode[ma], preds_by_mode[mb], utt_ids)
        print(f"  {cmp_name:<30} diff={delta:+.3f} pp ({ediff:+d} / {tot_n} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    ensure_v8_cache()
    assert SPLIT_JSON.exists(), f"Missing frozen split file: {SPLIT_JSON}"
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fresh_set = set(split_data["test_fresh_ids"])
    overlap_set = set(split_data["test_overlap_ids"])
    frozen_all_set = fresh_set | overlap_set

    a5_dev300_rate = compute_a5_exact_rate(CACHE_DIR / "dev.jsonl")
    a5_test1000_rate = compute_a5_exact_rate(CACHE_DIR / "test.jsonl")
    print(f"[Pre-Check] A_fixed_5x / B_stateful_5x exact rate: Dev300={a5_dev300_rate:.4f}, Test1000={a5_test1000_rate:.4f}")

    # 1. A_fixed_5x
    res_a5, t_a5 = run_train("fixed", downsample_rate=5, target_rate=a5_dev300_rate, frozen_test_ids=frozen_all_set)
    # 2. B_stateful_5x (逐块 Token 数严格对齐 A_fixed_5x)
    res_b5, t_b5 = run_train("stateful_fixed_merge", downsample_rate=5, target_rate=a5_dev300_rate, frozen_test_ids=frozen_all_set)
    # 3. C_v3 (沿用 6k 验证过的 0.2200 训练配方，再在全量 30k Dev300 精细校准至与 A5/B5 严格同预算)
    res_c_raw, t_c = run_train("open_merge", downsample_rate=4, target_rate=C_TRAIN_TARGET_RATE, frozen_test_ids=frozen_all_set)
    res_c_matched = fine_calibrate_and_eval_c_matched(target_dev300_rate=a5_dev300_rate, frozen_test_ids=frozen_all_set)

    # 验证 A5 和 B5 的实测 Token 率严格一致
    r_a = res_a5["test"]["avg_token_rate"]
    r_b = res_b5["test"]["avg_token_rate"]
    r_cm = res_c_matched["test"]["avg_token_rate"]
    print(f"\n[Budget Check Test1000] A_fixed_5x={r_a:.4f} | B_stateful_5x={r_b:.4f} | C_v3(tau*={res_c_matched['tau_star']:.3f})={r_cm:.4f}")
    assert abs(r_a - r_b) < 1e-4, f"B_stateful_5x rate {r_b} != A_fixed_5x rate {r_a}!"

    print("\n" + "=" * 128)
    print(f"{'Overall Run Summary (v10 30k Test1000)':<32} | {'Test%':<6} | {'S/D/I (%)':<16} | {'Rate':<6} | {'Tau':<5} | {'Wait(ms)':<9} | {'Grp 1/2/3/4':<18} | {'RTF':<5} | {'Hr':<4}")
    print("-" * 128)
    for name, t, sec in [
        ("1. A_fixed_5x", res_a5["test"], t_a5),
        ("2. B_stateful_5x", res_b5["test"], t_b5),
        (f"3. C_v3 (matched tau={res_c_matched['tau_star']:.3f})", res_c_matched["test"], t_c),
        ("   C_v3 (raw dev50 tau)", res_c_raw["test"], 0.0),
    ]:
        sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
        wait = f"{t['wait_ms_mean']:.0f}/{t['wait_ms_p95']:.0f}"
        grps = f"{t['grp_1_pct']:.1f}/{t['grp_2_pct']:.1f}/{t['grp_3_pct']:.1f}/{t['grp_4_pct']:.1f}"
        print(
            f"{name:<32} | {t['cer']:<6.2f} | {sdi:<16} | {t['avg_token_rate']:<6.4f} | "
            f"{t['emit_threshold']:<5.3f} | {wait:<9} | {grps:<18} | {t['decode_rtf']:<5.3f} | {sec/3600.0:<4.2f}"
        )

    preds_by_mode = {
        "fixed": load_preds_map(CKPT_DIR / "preds_fixed.jsonl"),
        "stateful_fixed_merge": load_preds_map(CKPT_DIR / "preds_stateful_fixed_merge.jsonl"),
        "open_merge_matched": load_preds_map(CKPT_DIR / "preds_open_merge_matched_a5.jsonl"),
    }
    for k, pm in preds_by_mode.items():
        assert set(pm.keys()) == frozen_all_set, f"[{k}] Roster mismatch!"

    common_all = sorted(frozen_all_set)
    fresh_ids = sorted(fresh_set)
    overlap_ids = sorted(overlap_set)
    print(f"\n[Roster Verified] All={len(common_all)}/1000 | Official-Fresh={len(fresh_ids)}/500 | v7-Overlap={len(overlap_ids)}/500")

    eval_slice_summary("Test-1000 (All)", common_all, preds_by_mode)
    eval_slice_summary("Test-Official-Fresh (500 Unseen Official AISHELL-1 Test Utts)", fresh_ids, preds_by_mode)
    eval_slice_summary("Test-v7-Overlap (500 Same Utts as v7/v9)", overlap_ids, preds_by_mode)


if __name__ == "__main__":
    main()
