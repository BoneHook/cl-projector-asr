#!/usr/bin/env python3
"""
单变量诊断实验（2x 对照 & 从完整断点续训更多 Epoch）：
完全固定 30k 缓存 (cache_v8_30000)、Qwen2.5-1.5B、attn-only LoRA、恒定 LR、seed=42、2x 压缩：
  - 支持从已完成断点无缝续训（例如 EPOCHS=5 时自动归档 ep03 结果至 archive_ep03/，
    并从 epoch_03 完整原子快照精确续训 Epoch 4/5、5/5，不会误跳过也不会复用旧 Dev300 缓存）；
  - 训完自动按 epoch 区分落盘 Dev300 评测（preds_b_2x_dev300_ep{EPOCHS}.jsonl），
    在 Dev300 与 Test-1000 上同时输出：
      * B_2x(EPOCHS) − B_2x(3ep)（纯加轮数的净收益）
      * B_2x(EPOCHS) − B_5x(3ep)（压缩损失）
      * B_2x(EPOCHS) − Native Paraformer [0,10,5]（剩余差距）
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from diag_dev300_paraformer_vs_b import DIAG_DIR, paired_bootstrap_ci
from run_v10_30k_tight import (
    CACHE_DIR,
    CKPT_DIR as V10_CKPT_DIR,
    DRIVE_ROOT,
    LLM_NAME,
    SPLIT_JSON,
    ensure_v8_cache,
    load_preds_map,
)
from streaming_asr_model import StreamingSpeechLLM
from train_eval import (
    CachedChunkDataset,
    evaluate_streaming,
    get_precision_config,
    load_checkpoint,
    load_llm_with_lora,
)

CKPT_2X_DIR = DRIVE_ROOT / "checkpoints_v10_30k_b_2x"
EPOCHS = int(os.environ.get("EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
SEED = 42


def get_completed_snapshot_epoch(ckpt_root: Path) -> int:
    ptr_path = ckpt_root / "stateful_fixed_merge" / "latest_ptr.json"
    if not ptr_path.exists():
        return 0
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    st_path = ckpt_root / "stateful_fixed_merge" / ptr["dir"] / "train_state.pt"
    if not st_path.exists():
        return 0
    st = torch.load(st_path, map_location="cpu", weights_only=False)
    return int(st.get("epoch", 0))


def archive_prior_epoch_results(ckpt_root: Path, prior_ep: int) -> None:
    """在从 prior_ep 续训到更高 EPOCHS 前，安全归档 prior_ep 的评测结果，供事后严格配对对比。"""
    if prior_ep <= 0:
        return
    arch_dir = ckpt_root / f"archive_ep{prior_ep:02d}"
    if arch_dir.exists() and (arch_dir / "results_stateful_fixed_merge.json").exists():
        return
    arch_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        "results_stateful_fixed_merge.json",
        "preds_stateful_fixed_merge.jsonl",
        "timing_b_2x.json",
        "metrics_b_2x_dev300.json",
        "preds_b_2x_dev300.jsonl",
        f"metrics_b_2x_dev300_ep{prior_ep}.json",
        f"preds_b_2x_dev300_ep{prior_ep}.jsonl",
    ]
    copied = []
    for fname in candidates:
        src = ckpt_root / fname
        if src.exists():
            shutil.copy2(src, arch_dir / fname)
            copied.append(fname)
    if copied:
        print(f"[Archive] Backed up ep{prior_ep:02d} results ({len(copied)} files) -> {arch_dir}")


def eval_b_2x_dev300(dev_records: List[Dict], epochs_tag: int) -> Tuple[Dict, Path]:
    pred_path = CKPT_2X_DIR / f"preds_b_2x_dev300_ep{epochs_tag}.jsonl"
    res_path = CKPT_2X_DIR / f"metrics_b_2x_dev300_ep{epochs_tag}.json"
    # 兼容旧版 ep03 未带后缀的缓存
    if epochs_tag == 3 and not pred_path.exists() and (CKPT_2X_DIR / "preds_b_2x_dev300.jsonl").exists():
        pred_path = CKPT_2X_DIR / "preds_b_2x_dev300.jsonl"
        res_path = CKPT_2X_DIR / "metrics_b_2x_dev300.json"

    expected_ids = {r["utt_id"] for r in dev_records}
    if pred_path.exists() and res_path.exists():
        pm = load_preds_map(pred_path)
        if set(pm.keys()) == expected_ids:
            print(f"[Skip] Found verified B_stateful_2x (ep{epochs_tag}) Dev300 predictions: {pred_path}")
            return json.loads(res_path.read_text(encoding="utf-8")), pred_path

    b_dir = CKPT_2X_DIR / "stateful_fixed_merge"
    assert (b_dir / "projector_best.pt").exists(), f"Missing B_2x checkpoint: {b_dir}/projector_best.pt"

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(
        LLM_NAME, amp_dtype=amp_dtype, use_4bit=False, lora_r=16, lora_targets="attn"
    )
    dev_ds = CachedChunkDataset(str(CACHE_DIR / "dev.jsonl"), tokenizer)
    d_enc = dev_ds[0]["d_enc"]

    model = StreamingSpeechLLM(
        llm=llm,
        d_enc=d_enc,
        d_proj=512,
        eoc_token_id=eoc_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        projector_mode="stateful_fixed_merge",
        downsample_rate=2,
        target_rate=0.50,
        budget_lambda=10.0,
        feedback_dropout=0.30,
    )
    device = next(model.llm.parameters()).device
    model.projector.to(device=device, dtype=torch.float32)
    load_checkpoint(model, str(b_dir), tag="best", device=device)

    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False),
        dtype=torch.long,
    )
    m = evaluate_streaming(
        model,
        dev_ds,
        tokenizer,
        prompt_ids,
        max_eval_samples=len(dev_ds),
        emit_threshold=0.5,
        save_preds_path=str(pred_path),
    )
    res_path.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] B_stateful_2x (ep{epochs_tag}) Dev300 -> {res_path}")
    return m, pred_path


def main():
    ensure_v8_cache()
    assert SPLIT_JSON.exists(), f"Missing frozen split: {SPLIT_JSON}"
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fresh_ids = list(split_data["test_fresh_ids"])
    overlap_ids = list(split_data["test_overlap_ids"])
    all_test_ids = fresh_ids + overlap_ids
    frozen_test_set = set(all_test_ids)

    res_file = CKPT_2X_DIR / "results_stateful_fixed_merge.json"
    pred_file = CKPT_2X_DIR / "preds_stateful_fixed_merge.jsonl"
    time_file = CKPT_2X_DIR / "timing_b_2x.json"

    done_ep = get_completed_snapshot_epoch(CKPT_2X_DIR)
    eval_ep = 0
    if time_file.exists():
        eval_ep = int(json.loads(time_file.read_text(encoding="utf-8")).get("epochs", 0))

    # 若目标 EPOCHS 高于已完成轮数，先归档旧轮结果，确保续训不会覆盖历史基线
    if done_ep > 0 and done_ep < EPOCHS:
        archive_prior_epoch_results(CKPT_2X_DIR, done_ep)

    already_done = (
        done_ep >= EPOCHS
        and eval_ep >= EPOCHS
        and res_file.exists()
        and pred_file.exists()
        and set(load_preds_map(pred_file).keys()) == frozen_test_set
    )

    if already_done:
        print(
            f"[Skip] B_stateful_2x already trained (done_ep={done_ep}) & Test1000 verified "
            f"for EPOCHS={EPOCHS}: {res_file}"
        )
    else:
        print(
            f"[Train/Resume] Target EPOCHS={EPOCHS} (current snapshot done_ep={done_ep}, "
            f"last evaluated_ep={eval_ep})"
        )
        CKPT_2X_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(REPO_DIR / "src" / "train_eval.py"),
            "--cache_dir", str(CACHE_DIR),
            "--save_dir", str(CKPT_2X_DIR),
            "--llm_name", LLM_NAME,
            "--mode", "stateful_fixed_merge",
            "--d_proj", "512",
            "--downsample_rate", "2",
            "--target_rate", "0.50",
            "--budget_lambda", "10.0",
            "--feedback_dropout", "0.30",
            "--seed", str(SEED),
            "--epochs", str(EPOCHS),
            "--batch_size", str(BATCH_SIZE),
            "--grad_accum", str(GRAD_ACCUM),
            "--lr_proj", "1e-3",
            "--lr_lora", "2e-4",
            "--lr_schedule", "constant",
            "--lora_targets", "attn",
            "--lora_r", "16",
            "--max_eval_samples", str(len(all_test_ids)),
        ]
        print(f"\n[RUN] {' '.join(cmd)}")
        t0 = time.time()
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        time_file.write_text(
            json.dumps(
                {
                    "elapsed_sec": round(elapsed, 2),
                    "epochs": EPOCHS,
                    "resumed_from_epoch": done_ep,
                    "batch_size": BATCH_SIZE,
                    "grad_accum": GRAD_ACCUM,
                    "downsample_rate": 2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # 1. Dev300 对照（Native Paraformer vs B_2x(EPOCHS) vs B_2x(3ep) vs B_5x(3ep)）
    dev_records = [
        json.loads(l) for l in (CACHE_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    dev_ids = [r["utt_id"] for r in dev_records]
    m_2x_dev, pred_2x_dev_path = eval_b_2x_dev300(dev_records, epochs_tag=EPOCHS)
    preds_2x_dev = load_preds_map(pred_2x_dev_path)

    arch3_dir = CKPT_2X_DIR / "archive_ep03"
    arch3_dev_m_p = arch3_dir / "metrics_b_2x_dev300.json"
    arch3_dev_pred_p = arch3_dir / "preds_b_2x_dev300.jsonl"
    arch3_test_m_p = arch3_dir / "results_stateful_fixed_merge.json"
    arch3_test_pred_p = arch3_dir / "preds_stateful_fixed_merge.jsonl"

    print("\n" + "=" * 108)
    print(f"Dev300 Diagnosis (EPOCHS={EPOCHS}, N={len(dev_ids)}, RefChars={m_2x_dev['total_ref_chars']})")
    print("=" * 108)
    rows_dev = []
    pf_res_p = DIAG_DIR / "metrics_paraformer_dev300.json"
    b5_res_p = DIAG_DIR / "metrics_b_stateful_dev300.json"
    if pf_res_p.exists():
        rows_dev.append(("1. Native Paraformer [0,10,5]", json.loads(pf_res_p.read_text(encoding="utf-8"))))
    rows_dev.append((f"2. B_stateful_2x ({EPOCHS}ep, attn, const)", m_2x_dev))
    if EPOCHS > 3 and arch3_dev_m_p.exists():
        rows_dev.append(("3. B_stateful_2x (3ep archived, attn, const)", json.loads(arch3_dev_m_p.read_text(encoding="utf-8"))))
    if b5_res_p.exists():
        rows_dev.append(("4. B_stateful_5x (3ep, attn, const)", json.loads(b5_res_p.read_text(encoding="utf-8"))))

    print(f"{'System':<46} | {'CER%':>6} | {'S/D/I (%)':>14} | {'S/D/I (cnt)':>14} | {'Bnd%':>6} | {'Rate':>6}")
    print("-" * 108)
    for name, m in rows_dev:
        sdi_p = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        rate_s = f"{m['avg_token_rate']:.4f}" if "avg_token_rate" in m else "   N/A"
        print(f"{name:<46} | {m['cer']:>6.2f} | {sdi_p:>14} | {sdi_c:>14} | {m['boundary_cer']:>6.2f} | {rate_s:>6}")

    print("\n[Paired Bootstrap 95% CI on Dev300]")
    if EPOCHS > 3 and arch3_dev_pred_p.exists():
        preds_3ep_dev = load_preds_map(arch3_dev_pred_p)
        diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_dev, preds_3ep_dev, dev_ids)
        print(f"  Epoch Gain  (B_2x_{EPOCHS}ep - B_2x_3ep) : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")
    if (DIAG_DIR / "preds_b_stateful_dev300.jsonl").exists():
        preds_5x_dev = load_preds_map(DIAG_DIR / "preds_b_stateful_dev300.jsonl")
        diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_dev, preds_5x_dev, dev_ids)
        print(f"  Compression (B_2x_{EPOCHS}ep - B_5x_3ep) : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")
    if (DIAG_DIR / "preds_paraformer_dev300.jsonl").exists():
        preds_pf_dev = load_preds_map(DIAG_DIR / "preds_paraformer_dev300.jsonl")
        diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_dev, preds_pf_dev, dev_ids)
        print(f"  Remaining   (B_2x_{EPOCHS}ep - Paraform) : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")

    # 2. Test-1000 对照（B_2x(EPOCHS) vs B_2x(3ep) & B_5x(3ep)）
    preds_2x_test = load_preds_map(pred_file)
    m_2x_test = json.loads(res_file.read_text(encoding="utf-8"))["test"]
    print("\n" + "=" * 108)
    print(f"Test-1000 Paired Comparison (B_2x_{EPOCHS}ep CER={m_2x_test['cer']:.2f}%, Rate={m_2x_test['avg_token_rate']:.4f})")
    print("=" * 108)
    if EPOCHS > 3 and arch3_test_pred_p.exists():
        preds_3ep_test = load_preds_map(arch3_test_pred_p)
        m_3ep_test = json.loads(arch3_test_m_p.read_text(encoding="utf-8"))["test"]
        print(f"[vs B_2x_3ep (CER={m_3ep_test['cer']:.2f}%)]")
        for sl_name, sl_ids in [
            ("Test-1000 (All)", all_test_ids),
            ("Test-Official-Fresh (500)", fresh_ids),
            ("Test-v7-Overlap (500)", overlap_ids),
        ]:
            diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_test, preds_3ep_test, sl_ids)
            print(f"  {sl_name:<26}: B_2x_{EPOCHS}ep - B_2x_3ep = {diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")

    b5_test_pred_p = V10_CKPT_DIR / "preds_stateful_fixed_merge.jsonl"
    if b5_test_pred_p.exists():
        preds_5x_test = load_preds_map(b5_test_pred_p)
        print("[vs B_5x_3ep (CER=14.67%)]")
        for sl_name, sl_ids in [
            ("Test-1000 (All)", all_test_ids),
            ("Test-Official-Fresh (500)", fresh_ids),
            ("Test-v7-Overlap (500)", overlap_ids),
        ]:
            diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_test, preds_5x_test, sl_ids)
            print(f"  {sl_name:<26}: B_2x_{EPOCHS}ep - B_5x_3ep = {diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
