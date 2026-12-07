#!/usr/bin/env python3
"""
免重训精确同预算检验（约 16 分钟）：
1. 加载已冻结的 v9 C_v3 (checkpoints_v9_tight_6000/open_merge, best)；
2. 在全量 Dev300 上精细扫描阈值 tau ∈ [0.50, 0.51, ..., 0.58]（纯 Projector 前向，约 3 秒），
   精确锁定实测 Token 率最贴近 A_fixed_5x Dev300 实测率 (0.2053) 的阈值 tau*；
3. 冻结 tau*，在 Test500 (7,084 字) 上流式评测 C_v3(tau*)，并与 A_fixed_5x 做严格同预算对比 + 配对 Bootstrap 95% CI！
"""
import json
import os
import random
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from metrics import compute_streaming_metrics, levenshtein_align, normalize_zh_text
from streaming_asr_model import StreamingSpeechLLM
from train_eval import (
    CachedChunkDataset,
    evaluate_streaming,
    get_precision_config,
    load_checkpoint,
    load_llm_with_lora,
)

CACHE_ROOT = Path(os.environ.get("CACHE_ROOT", "/content/data/cache_v7_6000"))
FA_DIR = CACHE_ROOT / "fa_zh"
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/cl_projector_asr"))
SYNC_TAR = DRIVE_ROOT / "cache_v7_6000.tar"
CKPT_DIR = DRIVE_ROOT / "checkpoints_v9_tight_6000"
LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")


def ensure_cache():
    if (FA_DIR / "dev.jsonl").exists() and (FA_DIR / "test.jsonl").exists():
        return
    with tarfile.open(SYNC_TAR, "r") as tf:
        names = tf.getnames()
        has_top = any(n.startswith(CACHE_ROOT.name + "/") or n == CACHE_ROOT.name for n in names[:20])
        dest = CACHE_ROOT.parent if has_top else CACHE_ROOT
        dest.mkdir(parents=True, exist_ok=True)
        tf.extractall(dest)


@torch.no_grad()
def compute_a5_dev300_rate(dev_ds: CachedChunkDataset) -> float:
    tot_f = tot_t = 0
    for i in range(len(dev_ds)):
        for ch in dev_ds[i]["encoder_chunks"]:
            T_c = int(ch.size(0))
            if T_c > 0:
                tot_f += T_c
                tot_t += (T_c + 4) // 5
    return tot_t / max(tot_f, 1)


@torch.no_grad()
def fine_calibrate_open_merge_dev300(
    model: StreamingSpeechLLM, dev_ds: CachedChunkDataset, target_rate: float
) -> Tuple[float, float]:
    proj = model.projector
    proj.eval()
    device = next(proj.parameters()).device
    dtype = next(proj.parameters()).dtype

    grid = [round(0.48 + 0.005 * k, 3) for k in range(25)]  # 0.480 .. 0.600 步长 0.005
    best_tau, best_rate, best_gap = 0.50, 0.0, 999.0
    print(f"\n[Fine Calib] Scanning {len(grid)} thresholds on ALL Dev{len(dev_ds)} vs target_rate={target_rate:.4f}:")
    for tau in grid:
        tot_f = tot_t = 0
        for i in range(len(dev_ds)):
            state = proj.init_state(1, device=device, dtype=dtype)
            chunks = dev_ds[i]["encoder_chunks"]
            for c, h_c in enumerate(chunks):
                h_c = h_c.to(device=device, dtype=dtype)
                tot_f += h_c.size(0)
                emitted, _, state, _ = proj.forward_chunk(
                    h_c.unsqueeze(0),
                    llm_fb=None,
                    state=state,
                    is_final=(c == len(chunks) - 1),
                    emit_threshold=tau,
                )
                tot_t += emitted[0].size(0)
        rate = tot_t / max(tot_f, 1)
        gap = abs(rate - target_rate)
        if tau in (0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56) or gap < best_gap:
            print(f"  tau={tau:.3f} -> Dev{len(dev_ds)} rate={rate:.4f} (gap={gap:.4f})")
        if gap < best_gap:
            best_gap, best_tau, best_rate = gap, tau, rate

    print(f"[Fine Calib] Frozen tau*={best_tau:.3f} (Dev{len(dev_ds)} rate={best_rate:.4f}, target={target_rate:.4f}, gap={best_gap:.4f})")
    return best_tau, best_rate


def paired_bootstrap_ci(
    rows_a: Dict[str, Dict], rows_b: Dict[str, Dict], ids: List[str], n_boot: int = 5000, seed: int = 42
) -> Tuple[float, float, float, int, int]:
    pairs = []
    ea_tot = eb_tot = n_tot = 0
    for u in ids:
        ref_n = normalize_zh_text(rows_a[u]["ref"])
        assert ref_n == normalize_zh_text(rows_b[u]["ref"])
        if not ref_n:
            continue
        ea, _ = levenshtein_align(ref_n, normalize_zh_text(rows_a[u]["hyp"]))
        eb, _ = levenshtein_align(ref_n, normalize_zh_text(rows_b[u]["hyp"]))
        pairs.append((len(ref_n), ea - eb))
        ea_tot += ea
        eb_tot += eb
        n_tot += len(ref_n)
    delta = 100.0 * (ea_tot - eb_tot) / max(n_tot, 1)
    rng = random.Random(seed)
    k = len(pairs)
    ests = []
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=k)
        ests.append(100.0 * sum(d for _, d in sample) / max(sum(n for n, _ in sample), 1))
    ests.sort()
    return delta, ests[int(0.025 * n_boot) - 1], ests[int(0.975 * n_boot) - 1], (ea_tot - eb_tot), n_tot


def main():
    ensure_cache()
    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(LLM_NAME, amp_dtype=amp_dtype, use_4bit=False)

    dev_ds = CachedChunkDataset(str(FA_DIR / "dev.jsonl"), tokenizer)
    test_ds = CachedChunkDataset(str(FA_DIR / "test.jsonl"), tokenizer)
    d_enc = dev_ds[0]["d_enc"]

    target_dev_rate = compute_a5_dev300_rate(dev_ds)
    print(f"[Target] A_fixed_5x exact Dev{len(dev_ds)} rate = {target_dev_rate:.4f}")

    model = StreamingSpeechLLM(
        llm=llm, d_enc=d_enc, d_proj=512,
        eoc_token_id=eoc_id, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        projector_mode="open_merge", downsample_rate=4, target_rate=0.2200, budget_lambda=10.0,
    )
    device = next(model.llm.parameters()).device
    model.projector.to(device=device, dtype=torch.float32)
    load_checkpoint(model, str(CKPT_DIR / "open_merge"), tag="best", device=device)
    model.eval()

    tau_star, dev300_rate = fine_calibrate_open_merge_dev300(model, dev_ds, target_rate=target_dev_rate)

    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False),
        dtype=torch.long,
    )
    preds_matched = CKPT_DIR / "preds_open_merge_matched_a5.jsonl"
    test_m = evaluate_streaming(
        model, test_ds, tokenizer, prompt_ids,
        max_eval_samples=500, emit_threshold=tau_star, save_preds_path=str(preds_matched),
    )
    test_m["emit_threshold"] = tau_star
    test_m["dev300_rate"] = round(dev300_rate, 4)

    res_out = CKPT_DIR / "results_open_merge_matched_a5.json"
    res_out.write_text(json.dumps({"tau_star": tau_star, "dev300_target": round(target_dev_rate, 4), "dev300_rate": round(dev300_rate, 4), "test": test_m}, indent=2, ensure_ascii=False), encoding="utf-8")

    # 对比 A_fixed_5x、C_v3(tau=0.50)、C_v3(matched tau*)
    res_a5 = json.loads((CKPT_DIR / "results_fixed.json").read_text(encoding="utf-8"))["test"]
    res_c50 = json.loads((CKPT_DIR / "results_open_merge.json").read_text(encoding="utf-8"))["test"]

    print("\n" + "=" * 124)
    print(f"{'Config (v9 6k Rate-Matched Test500)':<32} | {'CER%':<6} | {'S/D/I (%)':<16} | {'S/D/I (cnt)':<15} | {'Bnd%':<6} | {'Rate':<6} | {'Tau':<5} | {'Wait(ms)':<9} | {'Grp 1/2/3/4'}")
    print("-" * 124)
    for name, t in [
        ("1. A_fixed_5x (baseline)", res_a5),
        (f"2. C_v3 (matched tau={tau_star:.3f})", test_m),
        ("3. C_v3 (orig tau=0.500)", res_c50),
    ]:
        sdi_r = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
        sdi_c = f"{t['sub_cnt']}/{t['del_cnt']}/{t['ins_cnt']}"
        wait = f"{t['wait_ms_mean']:.0f}/{t['wait_ms_p95']:.0f}"
        grps = f"{t['grp_1_pct']:.1f}/{t['grp_2_pct']:.1f}/{t['grp_3_pct']:.1f}/{t['grp_4_pct']:.1f}"
        print(
            f"{name:<32} | {t['cer']:<6.2f} | {sdi_r:<16} | {sdi_c:<15} | {t['boundary_cer']:<6.2f} | "
            f"{t['avg_token_rate']:<6.4f} | {t['emit_threshold']:<5.3f} | {wait:<9} | {grps}"
        )

    load_p = lambda p: {r["utt_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}
    ra5 = load_p(CKPT_DIR / "preds_fixed.jsonl")
    rcm = load_p(preds_matched)
    ids = sorted(set(ra5) & set(rcm))
    assert len(ids) == len(ra5) == len(rcm) == 500

    delta, lo, hi, ediff, tot_n = paired_bootstrap_ci(rcm, ra5, ids)
    print("\n[Paired Bootstrap 95% CI (Strict Rate-Matched Test500)]")
    print(f"  C_v3(matched tau={tau_star:.3f}) - A_fixed_5x: diff={delta:+.3f} pp ({ediff:+d} / {tot_n} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
