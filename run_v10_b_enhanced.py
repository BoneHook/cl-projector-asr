#!/usr/bin/env python3
"""
Step 2：复用现有 30k 缓存（cache_v8_30000），保住 1.5B 和 4.87x 压缩不变，
仅增强训练配方，训练一组增强版 B_stateful_5x：
  - LoRA 扩展到全线性层（q/k/v/o + gate/up/down_proj, r=16）
  - 学习率调度改为 Warmup(5%) + Cosine 退火
  - 默认 5 epoch（可通过 EPOCHS 环境变量覆盖），原子断点续传，独立保存至 checkpoints_v10_30k_b_enhanced/

训练完成后自动在同一批 Dev300 和 Test1000 上与 Native Paraformer 及旧版 B_stateful_5x 做逐句配对对比。
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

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

ENH_CKPT_DIR = DRIVE_ROOT / "checkpoints_v10_30k_b_enhanced"
EPOCHS = int(os.environ.get("EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "1"))
LORA_R = int(os.environ.get("LORA_R", "16"))
WARMUP_RATIO = float(os.environ.get("WARMUP_RATIO", "0.05"))
SEED = 42


def eval_enhanced_dev300(dev_records: List[Dict]) -> Dict:
    pred_path = ENH_CKPT_DIR / "preds_b_enhanced_dev300.jsonl"
    res_path = ENH_CKPT_DIR / "metrics_b_enhanced_dev300.json"
    expected_ids = {r["utt_id"] for r in dev_records}

    if pred_path.exists() and res_path.exists():
        pm = load_preds_map(pred_path)
        if set(pm.keys()) == expected_ids:
            print(f"[Skip] Found verified B_enhanced Dev300 predictions: {pred_path}")
            return json.loads(res_path.read_text(encoding="utf-8"))

    b_dir = ENH_CKPT_DIR / "stateful_fixed_merge"
    assert (b_dir / "projector_best.pt").exists(), f"Missing enhanced B checkpoint: {b_dir}/projector_best.pt"

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(
        LLM_NAME, amp_dtype=amp_dtype, use_4bit=False, lora_r=LORA_R, lora_targets="all_linear"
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
        downsample_rate=5,
        target_rate=0.2057,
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
    print(f"[Saved] Enhanced B_stateful_5x Dev300 -> {res_path}")
    return m


def main():
    ensure_v8_cache()
    assert SPLIT_JSON.exists(), f"Missing frozen split: {SPLIT_JSON}"
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fresh_ids = list(split_data["test_fresh_ids"])
    overlap_ids = list(split_data["test_overlap_ids"])
    all_test_ids = fresh_ids + overlap_ids
    frozen_test_set = set(all_test_ids)

    res_file = ENH_CKPT_DIR / "results_stateful_fixed_merge.json"
    pred_file = ENH_CKPT_DIR / "preds_stateful_fixed_merge.jsonl"
    time_file = ENH_CKPT_DIR / "timing_b_enhanced.json"

    if res_file.exists() and pred_file.exists() and set(load_preds_map(pred_file).keys()) == frozen_test_set:
        print(f"[Skip] Enhanced B training & Test1000 already completed: {res_file}")
    else:
        ENH_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(REPO_DIR / "src" / "train_eval.py"),
            "--cache_dir", str(CACHE_DIR),
            "--save_dir", str(ENH_CKPT_DIR),
            "--llm_name", LLM_NAME,
            "--mode", "stateful_fixed_merge",
            "--d_proj", "512",
            "--downsample_rate", "5",
            "--target_rate", "0.2057",
            "--budget_lambda", "10.0",
            "--feedback_dropout", "0.30",
            "--seed", str(SEED),
            "--epochs", str(EPOCHS),
            "--batch_size", str(BATCH_SIZE),
            "--grad_accum", str(GRAD_ACCUM),
            "--lr_proj", "1e-3",
            "--lr_lora", "2e-4",
            "--lr_schedule", "cosine",
            "--warmup_ratio", str(WARMUP_RATIO),
            "--lora_targets", "all_linear",
            "--lora_r", str(LORA_R),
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
                    "batch_size": BATCH_SIZE,
                    "grad_accum": GRAD_ACCUM,
                    "lora_targets": "all_linear",
                    "lora_r": LORA_R,
                    "lr_schedule": "cosine",
                    "warmup_ratio": WARMUP_RATIO,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # 1. Dev300 三方对照（Native Paraformer vs Old B vs Enhanced B）
    dev_records = [
        json.loads(l) for l in (CACHE_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    dev_ids = [r["utt_id"] for r in dev_records]
    m_enh_dev = eval_enhanced_dev300(dev_records)
    enh_dev_preds = load_preds_map(ENH_CKPT_DIR / "preds_b_enhanced_dev300.jsonl")

    print("\n" + "=" * 100)
    print(f"Dev300 Comparison (N={len(dev_ids)}, RefChars={m_enh_dev['total_ref_chars']})")
    print("=" * 100)
    rows_dev = []
    pf_res_p = DIAG_DIR / "metrics_paraformer_dev300.json"
    b_old_res_p = DIAG_DIR / "metrics_b_stateful_dev300.json"
    if pf_res_p.exists():
        rows_dev.append(("1. Native Paraformer [0,10,5]", json.loads(pf_res_p.read_text(encoding="utf-8"))))
    if b_old_res_p.exists():
        rows_dev.append(("2. Old B_stateful_5x (attn, const, 3ep)", json.loads(b_old_res_p.read_text(encoding="utf-8"))))
    rows_dev.append((f"3. Enhanced B_stateful_5x (all_lin, cos, {EPOCHS}ep)", m_enh_dev))

    print(f"{'System':<48} | {'CER%':>6} | {'S/D/I (%)':>14} | {'S/D/I (cnt)':>14} | {'Bnd%':>6}")
    print("-" * 100)
    for name, m in rows_dev:
        sdi_p = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        print(f"{name:<48} | {m['cer']:>6.2f} | {sdi_p:>14} | {sdi_c:>14} | {m['boundary_cer']:>6.2f}")

    if (DIAG_DIR / "preds_b_stateful_dev300.jsonl").exists():
        old_dev_preds = load_preds_map(DIAG_DIR / "preds_b_stateful_dev300.jsonl")
        diff, lo, hi, dc, tr = paired_bootstrap_ci(enh_dev_preds, old_dev_preds, dev_ids)
        print(f"\n  [Dev300] Enhanced B - Old B : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")
    if (DIAG_DIR / "preds_paraformer_dev300.jsonl").exists():
        pf_dev_preds = load_preds_map(DIAG_DIR / "preds_paraformer_dev300.jsonl")
        diff, lo, hi, dc, tr = paired_bootstrap_ci(enh_dev_preds, pf_dev_preds, dev_ids)
        print(f"  [Dev300] Enhanced B - Paraformer : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")

    # 2. Test-1000 对照（Old B vs Enhanced B）
    old_test_pred_p = V10_CKPT_DIR / "preds_stateful_fixed_merge.jsonl"
    if old_test_pred_p.exists():
        old_test_preds = load_preds_map(old_test_pred_p)
        enh_test_preds = load_preds_map(pred_file)
        print("\n" + "=" * 100)
        print("Test-1000 Paired Comparison: Enhanced B vs Old B_stateful_5x")
        print("=" * 100)
        for sl_name, sl_ids in [
            ("Test-1000 (All)", all_test_ids),
            ("Test-Official-Fresh (500)", fresh_ids),
            ("Test-v7-Overlap (500)", overlap_ids),
        ]:
            diff, lo, hi, dc, tr = paired_bootstrap_ci(enh_test_preds, old_test_preds, sl_ids)
            print(f"  {sl_name:<26}: Enhanced B - Old B = {diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
