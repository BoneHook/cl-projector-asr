#!/usr/bin/env python3
"""
单变量压缩诊断实验（2x 对照）：
完全固定 30k 缓存 (cache_v8_30000)、Qwen2.5-1.5B、attn-only LoRA、3 epoch 恒定 LR、seed=42，
仅将 B_stateful 的压缩步长从 5x (rate=0.2053, 4.87x) 放宽到 2x (rate≈0.50, 2.0x)：
  - 独立保存至 Drive/checkpoints_v10_30k_b_2x/（支持每轮原子断点续传，绝不覆盖旧实验）；
  - 训完自动在完全相同的 Dev300（对比 Native Paraformer 2.05% 与旧 B_5x 15.12%）
    及 Test-1000（All / Official-Fresh / v7-Overlap）上输出配对 Bootstrap 95% CI。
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

CKPT_2X_DIR = DRIVE_ROOT / "checkpoints_v10_30k_b_2x"
EPOCHS = int(os.environ.get("EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
SEED = 42


def eval_b_2x_dev300(dev_records: List[Dict]) -> Dict:
    pred_path = CKPT_2X_DIR / "preds_b_2x_dev300.jsonl"
    res_path = CKPT_2X_DIR / "metrics_b_2x_dev300.json"
    expected_ids = {r["utt_id"] for r in dev_records}

    if pred_path.exists() and res_path.exists():
        pm = load_preds_map(pred_path)
        if set(pm.keys()) == expected_ids:
            print(f"[Skip] Found verified B_stateful_2x Dev300 predictions: {pred_path}")
            return json.loads(res_path.read_text(encoding="utf-8"))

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
    print(f"[Saved] B_stateful_2x Dev300 -> {res_path}")
    return m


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

    if res_file.exists() and pred_file.exists() and set(load_preds_map(pred_file).keys()) == frozen_test_set:
        print(f"[Skip] B_stateful_2x training & Test1000 already completed: {res_file}")
    else:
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
                    "batch_size": BATCH_SIZE,
                    "grad_accum": GRAD_ACCUM,
                    "downsample_rate": 2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # 1. Dev300 三方对照（Native Paraformer vs B_stateful_2x vs B_stateful_5x）
    dev_records = [
        json.loads(l) for l in (CACHE_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    dev_ids = [r["utt_id"] for r in dev_records]
    m_2x_dev = eval_b_2x_dev300(dev_records)
    preds_2x_dev = load_preds_map(CKPT_2X_DIR / "preds_b_2x_dev300.jsonl")

    print("\n" + "=" * 104)
    print(f"Dev300 Compression Diagnosis (N={len(dev_ids)}, RefChars={m_2x_dev['total_ref_chars']})")
    print("=" * 104)
    rows_dev = []
    pf_res_p = DIAG_DIR / "metrics_paraformer_dev300.json"
    b5_res_p = DIAG_DIR / "metrics_b_stateful_dev300.json"
    if pf_res_p.exists():
        rows_dev.append(("1. Native Paraformer [0,10,5]", json.loads(pf_res_p.read_text(encoding="utf-8"))))
    rows_dev.append(("2. B_stateful_2x (30k, 2.0x, same recipe)", m_2x_dev))
    if b5_res_p.exists():
        rows_dev.append(("3. B_stateful_5x (30k, 4.87x, same recipe)", json.loads(b5_res_p.read_text(encoding="utf-8"))))

    print(f"{'System':<44} | {'CER%':>6} | {'S/D/I (%)':>14} | {'S/D/I (cnt)':>14} | {'Bnd%':>6} | {'Rate':>6}")
    print("-" * 104)
    for name, m in rows_dev:
        sdi_p = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        rate_s = f"{m['avg_token_rate']:.4f}" if "avg_token_rate" in m else "   N/A"
        print(f"{name:<44} | {m['cer']:>6.2f} | {sdi_p:>14} | {sdi_c:>14} | {m['boundary_cer']:>6.2f} | {rate_s:>6}")

    print("\n[Paired Bootstrap 95% CI on Dev300]")
    if (DIAG_DIR / "preds_b_stateful_dev300.jsonl").exists():
        preds_5x_dev = load_preds_map(DIAG_DIR / "preds_b_stateful_dev300.jsonl")
        diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_dev, preds_5x_dev, dev_ids)
        print(f"  Compression (B_2x - B_5x)       : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")
    if (DIAG_DIR / "preds_paraformer_dev300.jsonl").exists():
        preds_pf_dev = load_preds_map(DIAG_DIR / "preds_paraformer_dev300.jsonl")
        diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_dev, preds_pf_dev, dev_ids)
        print(f"  Remaining   (B_2x - Paraformer) : diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")

    # 2. Test-1000 对照（B_2x vs B_5x）
    b5_test_pred_p = V10_CKPT_DIR / "preds_stateful_fixed_merge.jsonl"
    if b5_test_pred_p.exists():
        preds_5x_test = load_preds_map(b5_test_pred_p)
        preds_2x_test = load_preds_map(pred_file)
        m_2x_test = json.loads(res_file.read_text(encoding="utf-8"))["test"]
        print("\n" + "=" * 104)
        print(
            f"Test-1000 Paired Comparison: B_2x (CER={m_2x_test['cer']:.2f}%, Rate={m_2x_test['avg_token_rate']:.4f}) "
            f"vs B_5x (CER=14.67%, Rate=0.2053)"
        )
        print("=" * 104)
        for sl_name, sl_ids in [
            ("Test-1000 (All)", all_test_ids),
            ("Test-Official-Fresh (500)", fresh_ids),
            ("Test-v7-Overlap (500)", overlap_ids),
        ]:
            diff, lo, hi, dc, tr = paired_bootstrap_ci(preds_2x_test, preds_5x_test, sl_ids)
            print(f"  {sl_name:<26}: B_2x - B_5x = {diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
