"""
加载 30,000 条训练完成的 v6 第 4 轮收敛权重 (projector_latest.pt + lora_latest)，
在 100% 干净的 cache_v3_fixed/dev.jsonl (Dev100 校准实测发射率) 与
cache_v3_fixed/test.jsonl (全部 300 句独立测试集，4,506 个参考字) 上评测 A / C / D1，
并计算 C-A、D1-A、D1-C 三组逐句配对 Bootstrap 95% 置信区间。
"""

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))

from eval_v5_holdout200 import paired_bootstrap_ci
from metrics import compute_streaming_metrics, compute_wait_stats
from streaming_asr_model import StreamingSpeechLLM
from train_eval import (
    CachedChunkDataset,
    calibrate_threshold_on_dev,
    get_precision_config,
    load_checkpoint,
    load_llm_with_lora,
)


@torch.no_grad()
def eval_all_test(
    model: StreamingSpeechLLM,
    ds: CachedChunkDataset,
    tokenizer,
    prompt_ids: torch.Tensor,
    emit_threshold: float,
    save_preds_path: str,
) -> Tuple[Dict, List[str], List[str]]:
    model.eval()
    n = len(ds)
    ref_chunks_list, ref_texts, hyp_texts, pred_records = [], [], [], []
    tot_frames = tot_tokens = 0
    wait_steps_all = []
    group_hist = {1: 0, 2: 0, 3: 0, 4: 0}
    t0 = time.time()

    for idx in tqdm(range(n), desc=f"v6-30k Test300 ({model.projector_mode})"):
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
        for g in res["group_sizes"]:
            group_hist[min(max(g, 1), 4)] += 1

    elapsed = time.time() - t0
    os.makedirs(os.path.dirname(save_preds_path), exist_ok=True)
    with open(save_preds_path, "w", encoding="utf-8") as f:
        for rec in pred_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    m = compute_streaming_metrics(ref_chunks_list, hyp_texts)
    m.update(compute_wait_stats(wait_steps_all, step_ms=120.0))
    tot_grp = max(sum(group_hist.values()), 1)
    for k, v in group_hist.items():
        m[f"grp_{k}_pct"] = round(100.0 * v / tot_grp, 1)
    m["avg_token_rate"] = round(tot_tokens / max(tot_frames, 1), 4)
    m["compression_ratio"] = round(tot_frames / max(tot_tokens, 1), 2)
    m["decode_rtf"] = round(elapsed / max(tot_frames * 0.06, 1e-6), 3)
    m["emit_threshold"] = emit_threshold
    m["eval_samples"] = n
    return m, ref_texts, hyp_texts


def main():
    clean_cache = os.environ.get("FIXED_CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3_fixed")
    v6_dir = os.environ.get("SAVE_DIR_V6", "/content/drive/MyDrive/cl_projector_asr/checkpoints_v6_30000")
    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(llm_name, amp_dtype=amp_dtype)
    dev_ds = CachedChunkDataset(os.path.join(clean_cache, "dev.jsonl"), tokenizer)
    test_ds = CachedChunkDataset(os.path.join(clean_cache, "test.jsonl"), tokenizer)
    d_enc = test_ds[0]["d_enc"]
    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False),
        dtype=torch.long,
    )
    device = next(llm.parameters()).device

    modes = [
        ("A. fixed (30k)", "fixed"),
        ("C. open_merge (30k)", "open_merge"),
        ("D1. scorer_only (30k)", "closed_loop_scorer_only"),
    ]

    results = {}
    hyps_map = {}
    refs_all = None

    for label, mode in modes:
        ckpt_dir = os.path.join(v6_dir, mode)
        preds_path = os.path.join(v6_dir, f"preds_test300_{mode}.jsonl")
        res_path = os.path.join(v6_dir, f"results_test300_{mode}.json")

        model = StreamingSpeechLLM(
            llm=llm,
            d_enc=d_enc,
            d_proj=512,
            eoc_token_id=eoc_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            projector_mode=mode,
            downsample_rate=4,
            target_rate=0.2797,
        )
        model.projector.to(device=device, dtype=torch.float32)
        # 加载第 4 轮完整训练收敛的 latest 权重 (projector_latest.pt + lora_latest)
        load_checkpoint(model, ckpt_dir, tag="latest", device=device)

        tau = calibrate_threshold_on_dev(model, dev_ds, prompt_ids, target_rate=0.2797, n_calib=100)
        m, refs, hyps = eval_all_test(
            model=model,
            ds=test_ds,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            emit_threshold=tau,
            save_preds_path=preds_path,
        )
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
        results[mode] = (label, m)
        hyps_map[mode] = hyps
        refs_all = refs

    header = (
        f"{'Config (v6 30k Test300)':<24} | {'CER (%)':<7} | {'S / D / I (%)':<19} | "
        f"{'S/D/I cnt':<14} | {'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95':<13} | {'RTF':<5} | {'tau':<4}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for _, mode in modes:
        label, m = results[mode]
        sdi = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        cnt = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        wait = f"{m['wait_ms_mean']:.0f}/{m['wait_ms_p95']:.0f}ms"
        print(
            f"{label:<24} | {m['cer']:<7.3f} | {sdi:<19} | "
            f"{cnt:<14} | {m['boundary_cer']:<7.2f} | {m['avg_token_rate']:<6.4f} | {wait:<13} | {m['decode_rtf']:<5.3f} | {m['emit_threshold']:<4.2f}"
        )

    print(f"\n[v6 30k Test300 ({len(refs_all)} utts) Paired Bootstrap 95% CI]")
    for name, a_key, b_key in [
        ("C  - A ", "open_merge", "fixed"),
        ("D1 - A ", "closed_loop_scorer_only", "fixed"),
        ("D1 - C ", "closed_loop_scorer_only", "open_merge"),
    ]:
        delta, lo, hi = paired_bootstrap_ci(refs_all, hyps_map[a_key], hyps_map[b_key])
        print(f"  {name} CER diff: {delta:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
