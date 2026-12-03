"""
使用已冻结的 v5 checkpoint 与固定阈值 tau=0.50，对 cache_v3_fixed/test.jsonl 中
未参与过评测的后 200 句 (indices 100..299) 独立复评 C / D1 / D2，
并计算 D1-C 与 D1-D2 的逐句配对 Bootstrap 95% 置信区间。
"""

import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))

from metrics import compute_streaming_metrics, compute_wait_stats, levenshtein_align, normalize_zh_text
from streaming_asr_model import StreamingSpeechLLM
from train_eval import (
    CachedChunkDataset,
    get_precision_config,
    load_checkpoint,
    load_llm_with_lora,
)


def paired_bootstrap_ci(
    refs: List[str],
    hyps_a: List[str],
    hyps_b: List[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """计算 (CER_a - CER_b) 的点估计与逐句配对 Bootstrap 95% 区间（百分点）"""
    pairs = []
    for r_raw, ha_raw, hb_raw in zip(refs, hyps_a, hyps_b):
        r = normalize_zh_text(r_raw)
        if not r:
            continue
        ea, _ = levenshtein_align(r, normalize_zh_text(ha_raw))
        eb, _ = levenshtein_align(r, normalize_zh_text(hb_raw))
        pairs.append((len(r), ea - eb))

    total_n = sum(n for n, _ in pairs)
    delta = 100.0 * sum(d for _, d in pairs) / max(total_n, 1)

    rng = random.Random(seed)
    ests = []
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=len(pairs))
        ests.append(100.0 * sum(d for _, d in sample) / max(sum(n for n, _ in sample), 1))
    ests.sort()
    return delta, ests[int(0.025 * n_boot) - 1], ests[int(0.975 * n_boot) - 1]


@torch.no_grad()
def eval_slice(
    model: StreamingSpeechLLM,
    ds: CachedChunkDataset,
    tokenizer,
    prompt_ids: torch.Tensor,
    start_idx: int,
    end_idx: int,
    emit_threshold: float,
    save_preds_path: str,
) -> Tuple[Dict, List[str], List[str]]:
    model.eval()
    end_idx = min(len(ds), end_idx)
    ref_chunks_list, ref_texts, hyp_texts, pred_records = [], [], [], []
    tot_frames = tot_tokens = 0
    wait_steps_all = []
    t0 = time.time()

    for idx in tqdm(range(start_idx, end_idx), desc=f"Holdout200 ({model.projector_mode})"):
        item = ds[idx]
        res = model.generate_streaming(
            prompt_ids=prompt_ids,
            encoder_chunks=item["encoder_chunks"],
            max_new_tokens_per_chunk=8,
            emit_threshold=emit_threshold,
        )
        hyp = tokenizer.decode(res["generated_ids"], skip_special_tokens=True)
        chunk_hyps = [
            tokenizer.decode(c_ids, skip_special_tokens=True)
            for c_ids in res["chunk_generated_ids"]
        ]
        ref_chunks_list.append(item["chunk_texts_str"])
        ref_texts.append(item["text"])
        hyp_texts.append(hyp)
        pred_records.append(
            {
                "utt_id": item["utt_id"],
                "ref": item["text"],
                "hyp": hyp,
                "chunk_texts": item["chunk_texts_str"],
                "chunk_hyps": chunk_hyps,
                "token_rate": round(res["token_rate"], 4),
                "wait_steps": res["wait_steps"],
                "group_sizes": res["group_sizes"],
            }
        )
        tot_frames += res["total_frames"]
        tot_tokens += res["total_emitted_tokens"]
        wait_steps_all.extend(res["wait_steps"])

    elapsed = time.time() - t0
    os.makedirs(os.path.dirname(save_preds_path), exist_ok=True)
    with open(save_preds_path, "w", encoding="utf-8") as f:
        for rec in pred_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    m = compute_streaming_metrics(ref_chunks_list, hyp_texts)
    m.update(compute_wait_stats(wait_steps_all, step_ms=120.0))
    m["avg_token_rate"] = round(tot_tokens / max(tot_frames, 1), 4)
    m["compression_ratio"] = round(tot_frames / max(tot_tokens, 1), 2)
    m["decode_rtf"] = round(elapsed / max(tot_frames * 0.06, 1e-6), 3)
    m["emit_threshold"] = emit_threshold
    m["eval_samples"] = end_idx - start_idx
    return m, ref_texts, hyp_texts


def main():
    cache_dir = os.environ.get("FIXED_CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3_fixed")
    v5_dir = os.environ.get("SAVE_DIR_V5", "/content/drive/MyDrive/cl_projector_asr/checkpoints_v5_clean")
    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(llm_name, amp_dtype=amp_dtype)
    test_ds = CachedChunkDataset(os.path.join(cache_dir, "test.jsonl"), tokenizer)
    d_enc = test_ds[0]["d_enc"]
    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False),
        dtype=torch.long,
    )
    device = next(llm.parameters()).device

    modes = [
        ("C. open_merge", "open_merge", 0.50),
        ("D1. scorer_only", "closed_loop_scorer_only", 0.50),
        ("D2. closed_loop_full", "closed_loop_merge", 0.50),
    ]

    results = {}
    hyps_map = {}
    refs_200 = None

    for label, mode, fixed_tau in modes:
        ckpt_dir = os.path.join(v5_dir, mode)
        preds_path = os.path.join(v5_dir, f"preds_holdout200_{mode}.jsonl")
        res_path = os.path.join(v5_dir, f"results_holdout200_{mode}.json")

        model = StreamingSpeechLLM(
            llm=llm,
            d_enc=d_enc,
            d_proj=512,
            eoc_token_id=eoc_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            projector_mode=mode,
            target_rate=0.2797,
        )
        model.projector.to(device=device, dtype=torch.float32)
        load_checkpoint(model, ckpt_dir, tag="best", device=device)

        m, refs, hyps = eval_slice(
            model=model,
            ds=test_ds,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            start_idx=100,
            end_idx=300,
            emit_threshold=fixed_tau,
            save_preds_path=preds_path,
        )
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
        results[mode] = (label, m)
        hyps_map[mode] = hyps
        refs_200 = refs

    header = (
        f"{'Config (Holdout 200)':<23} | {'CER (%)':<7} | {'S / D / I (%)':<19} | "
        f"{'S/D/I cnt':<14} | {'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95':<13} | {'RTF':<5}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for _, mode, _ in modes:
        label, m = results[mode]
        sdi = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        cnt = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        wait = f"{m['wait_ms_mean']:.0f}/{m['wait_ms_p95']:.0f}ms"
        print(
            f"{label:<23} | {m['cer']:<7.3f} | {sdi:<19} | "
            f"{cnt:<14} | {m['boundary_cer']:<7.2f} | {m['avg_token_rate']:<6.4f} | {wait:<13} | {m['decode_rtf']:<5.3f}"
        )

    d_c, lo_c, hi_c = paired_bootstrap_ci(refs_200, hyps_map["closed_loop_scorer_only"], hyps_map["open_merge"])
    d_d2, lo_d2, hi_d2 = paired_bootstrap_ci(refs_200, hyps_map["closed_loop_scorer_only"], hyps_map["closed_loop_merge"])
    print(f"\n[Holdout 200 Paired Bootstrap 95% CI]")
    print(f"  D1 - C  CER diff: {d_c:+.3f} pp  95% CI [{lo_c:+.3f}, {hi_c:+.3f}]")
    print(f"  D1 - D2 CER diff: {d_d2:+.3f} pp  95% CI [{lo_d2:+.3f}, {hi_d2:+.3f}]")


if __name__ == "__main__":
    main()
