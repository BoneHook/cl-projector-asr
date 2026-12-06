#!/usr/bin/env python3
"""
v7 零扣帧修复验证脚本（零数据重提！直接复用已核验 cache_v7_6000/fa_zh）：
- 保留 StatefulCausalConv2x 跨块末尾 2 帧真实左上下文历史（消除 A_fixed 边界断层）；
- 消除块末 60–180ms 扣帧（flush_chunk=True + is_chunk_end 块末吐出），彻底对齐 fa-zh 0% 提前监督；
- 严格对齐已跑完的 A_fixed (24.93%, target_rate=0.3047)，仅跑：
  1. D1_v3 (closed_loop_scorer_only, zero-holdback)
  2. C_v3  (open_merge, zero-holdback)
"""
import json
import os
import random
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.metrics import levenshtein_align, normalize_zh_text

CACHE_ROOT = Path(os.environ.get("CACHE_ROOT", "/content/data/cache_v7_6000"))
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/cl_projector_asr"))
SYNC_TAR = DRIVE_ROOT / "cache_v7_6000.tar"
FA_DIR = CACHE_ROOT / "fa_zh"

OLD_CKPT_DIR = DRIVE_ROOT / "checkpoints_v7_6000" / "fa_zh"
NEW_CKPT_DIR = DRIVE_ROOT / "checkpoints_v7_6000" / "fa_zh_zero_holdback"

LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
EPOCHS = int(os.environ.get("EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
MAX_TEST = int(os.environ.get("MAX_TEST", "500"))


def ensure_cache():
    if (FA_DIR / "train.jsonl").exists() and (FA_DIR / "test.jsonl").exists():
        print(f"[Cache] Found existing {FA_DIR}, skipping extraction!")
        return
    if SYNC_TAR.exists():
        print(f"[Cache] Restoring {CACHE_ROOT} from {SYNC_TAR}...")
        CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(SYNC_TAR, "r") as tf:
            tf.extractall(CACHE_ROOT)
        if (FA_DIR / "train.jsonl").exists():
            print("[Cache] Restored successfully!")
            return
    raise FileNotFoundError(f"未找到 {FA_DIR} 或备份 {SYNC_TAR}！")


def run_train(mode: str, target_rate: float):
    res_file = NEW_CKPT_DIR / f"results_{mode}.json"
    if res_file.exists():
        print(f"[Skip] Already completed: {res_file}")
        return json.loads(res_file.read_text(encoding="utf-8"))

    NEW_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "src" / "train_eval.py"),
        "--cache_dir", str(FA_DIR),
        "--save_dir", str(NEW_CKPT_DIR),
        "--llm_name", LLM_NAME,
        "--mode", mode,
        "--d_proj", "512",
        "--downsample_rate", "4",
        "--target_rate", f"{target_rate:.4f}",
        "--budget_lambda", "10.0",
        "--feedback_dropout", "0.30",
        "--seed", "42",
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH_SIZE),
        "--grad_accum", str(GRAD_ACCUM),
        "--lr_proj", "1e-3",
        "--lr_lora", "2e-4",
        "--max_eval_samples", str(MAX_TEST),
    ]
    print("\n[RUN]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return json.loads(res_file.read_text(encoding="utf-8"))


def paired_bootstrap(pred_a: Path, pred_b: Path, label: str, n_boot: int = 5000):
    if not (pred_a.exists() and pred_b.exists()):
        return
    rows_a = {r["utt_id"]: r for r in (json.loads(l) for l in pred_a.read_text(encoding="utf-8").splitlines() if l.strip())}
    rows_b = {r["utt_id"]: r for r in (json.loads(l) for l in pred_b.read_text(encoding="utf-8").splitlines() if l.strip())}
    common = sorted(set(rows_a) & set(rows_b))
    if not common:
        return

    assert len(common) == len(rows_a) == len(rows_b), f"utt_id mismatch: {len(common)} vs {len(rows_a)} / {len(rows_b)}"

    per_a, per_b = [], []
    for u in common:
        ra, rb = rows_a[u], rows_b[u]
        ref_n = normalize_zh_text(ra["ref"])
        if not ref_n:
            continue
        ea, _ = levenshtein_align(ref_n, normalize_zh_text(ra["hyp"]))
        eb, _ = levenshtein_align(ref_n, normalize_zh_text(rb["hyp"]))
        n_ref = len(ref_n)
        per_a.append((ea, n_ref))
        per_b.append((eb, n_ref))

    obs_a = sum(e for e, _ in per_a) / max(1, sum(n for _, n in per_a)) * 100.0
    obs_b = sum(e for e, _ in per_b) / max(1, sum(n for _, n in per_b)) * 100.0
    obs_diff = obs_a - obs_b

    rng = random.Random(42)
    N = len(common)
    diffs = []
    for _ in range(n_boot):
        ea = eb = nr = 0
        for _ in range(N):
            idx = rng.randrange(N)
            ea += per_a[idx][0]
            eb += per_b[idx][0]
            nr += per_a[idx][1]
        diffs.append((ea - eb) / max(1, nr) * 100.0)
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
    print(f"  {label:<28} CER diff: {obs_diff:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    ensure_cache()

    a_res_file = OLD_CKPT_DIR / "results_fixed.json"
    if a_res_file.exists():
        res_a = json.loads(a_res_file.read_text(encoding="utf-8"))
        locked_rate = float(res_a["test"]["avg_token_rate"])
        print(f"[Budget] Loaded A_fixed empirical target_rate={locked_rate:.4f} (Test CER={res_a['test']['cer']:.2f}%)")
    else:
        res_a = None
        locked_rate = 0.3047

    # 1. 先跑零扣帧 D1_v3（第 2 轮约 28 分钟即可直接看 Dev50 是否打穿 30%！）
    res_d1_v3 = run_train("closed_loop_scorer_only", target_rate=locked_rate)
    # 2. 再跑零扣帧 C_v3（严格同条件开环 vs 闭环对照）
    res_c_v3 = run_train("open_merge", target_rate=locked_rate)

    def load_opt(p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    rows = [
        ("1. A_fixed (fa_zh)", res_a),
        ("2. D1_holdback (old)", load_opt(OLD_CKPT_DIR / "results_closed_loop_scorer_only.json")),
        ("3. C_v3 (zero-holdback)", res_c_v3),
        ("4. D1_v3 (zero-holdback)", res_d1_v3),
    ]

    print("\n" + "=" * 112)
    print(f"{'Config (v7 fa_zh Test500)':<28} | {'Dev50':<6} | {'Test CER':<8} | {'S / D / I (%)':<19} | {'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95':<13} | {'RTF':<5}")
    print("-" * 112)
    for name, r in rows:
        if r is None:
            continue
        t = r["test"]
        d = r.get("dev50") or r.get("dev") or {"cer": 0.0}
        sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
        wait = f"{t['wait_ms_mean']:.0f}/{t['wait_ms_p95']:.0f}ms"
        print(
            f"{name:<28} | {d['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<19} | "
            f"{t['boundary_cer']:<7.2f} | {t['avg_token_rate']:<6.4f} | {wait:<13} | {t['decode_rtf']:<5.3f}"
        )

    print("\n[v7 Test (500 utts) Paired Bootstrap 95% CI]")
    paired_bootstrap(
        NEW_CKPT_DIR / "preds_closed_loop_scorer_only.jsonl",
        OLD_CKPT_DIR / "preds_fixed.jsonl",
        "D1_v3 - A_fixed",
    )
    paired_bootstrap(
        NEW_CKPT_DIR / "preds_closed_loop_scorer_only.jsonl",
        NEW_CKPT_DIR / "preds_open_merge.jsonl",
        "D1_v3 - C_v3 (closed-loop)",
    )
    paired_bootstrap(
        NEW_CKPT_DIR / "preds_closed_loop_scorer_only.jsonl",
        OLD_CKPT_DIR / "preds_closed_loop_scorer_only.jsonl",
        "D1_v3 - D1_old (holdback)",
    )


if __name__ == "__main__":
    main()
