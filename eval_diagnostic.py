import json
import os
import sys
import time
from typing import Dict, List

import torch
from tqdm import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))

from metrics import compute_streaming_metrics, compute_wait_stats, levenshtein_align, normalize_zh_text
from streaming_asr_model import StreamingSpeechLLM
from train_eval import (
    CachedChunkDataset,
    calibrate_threshold_on_dev,
    get_precision_config,
    load_checkpoint,
    load_llm_with_lora,
)


def compute_error_transitions(ref_texts: List[str], hyp_c_list: List[str], hyp_d_list: List[str]) -> Dict:
    """统计 C 替换错的参考字在 D 中有多少被认对 (S->M)、仍错 (S->S)、或变成漏字 (S->D)"""
    s_to_m = s_to_s = s_to_d = 0
    m_to_m = m_to_s = m_to_d = 0
    d_to_m = d_to_s = d_to_d = 0

    for ref_raw, hc_raw, hd_raw in zip(ref_texts, hyp_c_list, hyp_d_list):
        ref = normalize_zh_text(ref_raw)
        hc = normalize_zh_text(hc_raw)
        hd = normalize_zh_text(hd_raw)
        if not ref:
            continue
        _, path_c = levenshtein_align(ref, hc)
        _, path_d = levenshtein_align(ref, hd)
        op_c = {r_idx: op for op, r_idx, _ in path_c if r_idx >= 0}
        op_d = {r_idx: op for op, r_idx, _ in path_d if r_idx >= 0}
        for i in range(len(ref)):
            oc, od = op_c.get(i, "D"), op_d.get(i, "D")
            if oc == "S":
                if od == "M":
                    s_to_m += 1
                elif od == "S":
                    s_to_s += 1
                else:
                    s_to_d += 1
            elif oc == "M":
                if od == "M":
                    m_to_m += 1
                elif od == "S":
                    m_to_s += 1
                else:
                    m_to_d += 1
            elif oc == "D":
                if od == "M":
                    d_to_m += 1
                elif od == "S":
                    d_to_s += 1
                else:
                    d_to_d += 1

    return {
        "C_Sub -> D_Match": s_to_m,
        "C_Sub -> D_Sub": s_to_s,
        "C_Sub -> D_Del": s_to_d,
        "C_Match -> D_Match": m_to_m,
        "C_Match -> D_Sub": m_to_s,
        "C_Match -> D_Del": m_to_d,
        "C_Del -> D_Match": d_to_m,
        "C_Del -> D_Sub": d_to_s,
        "C_Del -> D_Del": d_to_d,
    }


@torch.no_grad()
def run_eval_with_hyps(model, ds, tokenizer, prompt_ids, max_eval=100, emit_threshold=0.5):
    model.eval()
    n = min(len(ds), max_eval)
    ref_chunks_list, ref_texts, hyp_texts = [], [], []
    tot_frames = tot_tokens = 0
    wait_steps_all = []
    t0 = time.time()
    for i in tqdm(range(n), desc=f"Eval ({model.projector_mode})"):
        item = ds[i]
        res = model.generate_streaming(
            prompt_ids, item["encoder_chunks"], max_new_tokens_per_chunk=8, emit_threshold=emit_threshold
        )
        hyp = tokenizer.decode(res["generated_ids"], skip_special_tokens=True)
        ref_chunks_list.append(item["chunk_texts_str"])
        ref_texts.append(item["text"])
        hyp_texts.append(hyp)
        tot_frames += res["total_frames"]
        tot_tokens += res["total_emitted_tokens"]
        wait_steps_all.extend(res["wait_steps"])

    elapsed = time.time() - t0
    m = compute_streaming_metrics(ref_chunks_list, hyp_texts)
    m.update(compute_wait_stats(wait_steps_all, step_ms=120.0))
    m["avg_token_rate"] = round(tot_tokens / max(tot_frames, 1), 4)
    m["decode_rtf"] = round(elapsed / max(tot_frames * 0.06, 1e-6), 3)
    m["emit_threshold"] = emit_threshold
    return m, ref_texts, hyp_texts


def main():
    fixed_cache = os.environ.get("FIXED_CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3_fixed")
    v3_fixed = "/content/drive/MyDrive/cl_projector_asr/checkpoints_v3/fixed"
    v4_dir = "/content/drive/MyDrive/cl_projector_asr/checkpoints_v4"
    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(llm_name, amp_dtype=amp_dtype)
    dev_ds = CachedChunkDataset(os.path.join(fixed_cache, "dev.jsonl"), tokenizer)
    test_ds = CachedChunkDataset(os.path.join(fixed_cache, "test.jsonl"), tokenizer)
    d_enc = dev_ds[0]["d_enc"]
    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False), dtype=torch.long
    )
    device = next(llm.parameters()).device

    configs = [
        ("A. fixed", "fixed", v3_fixed, 4),
        ("B. stateful_fixed", "stateful_fixed_merge", f"{v4_dir}/stateful_fixed_merge", 4),
        ("C. open_merge", "open_merge", f"{v4_dir}/open_merge", 4),
        ("D. closed_loop(max4)", "closed_loop_merge", f"{v4_dir}/closed_loop_merge", 4),
        ("D'. closed_loop(max3)", "closed_loop_merge", f"{v4_dir}/closed_loop_merge", 3),
    ]

    results = {}
    hyps_store = {}
    ref_texts_store = None

    for label, mode, ckpt_dir, max_g in configs:
        if not os.path.exists(os.path.join(ckpt_dir, "projector_best.pt")):
            print(f"[SKIP] Missing {ckpt_dir}")
            continue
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
        # 若为 D'，仅在推理时将最大组长从 4 降到 3 并在 Dev50 上重新校准实测发射率
        if hasattr(model.projector, "max_group_size"):
            model.projector.max_group_size = max_g

        tau = calibrate_threshold_on_dev(model, dev_ds, prompt_ids, target_rate=0.2797, n_calib=50)
        m, refs, hyps = run_eval_with_hyps(model, test_ds, tokenizer, prompt_ids, max_eval=100, emit_threshold=tau)
        results[label] = m
        hyps_store[label] = hyps
        ref_texts_store = refs

    header = (
        f"{'Config (Clean Ref)':<23} | {'Test CER':<8} | {'S / D / I (%)':<19} | "
        f"{'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95(ms)':<17} | {'tau':<4}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for label, m in results.items():
        sdi = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        wait = f"{m['wait_ms_mean']:.0f} / {m['wait_ms_p95']:.0f}"
        print(
            f"{label:<23} | {m['cer']:<8.2f} | {sdi:<19} | "
            f"{m['boundary_cer']:<7.2f} | {m['avg_token_rate']:<6.4f} | {wait:<17} | {m['emit_threshold']:<4.2f}"
        )

    if "C. open_merge" in hyps_store and "D. closed_loop(max4)" in hyps_store:
        print("\n[Error Transition: C vs D (max4)]")
        print(json.dumps(compute_error_transitions(ref_texts_store, hyps_store["C. open_merge"], hyps_store["D. closed_loop(max4)"]), indent=2, ensure_ascii=False))
    if "C. open_merge" in hyps_store and "D'. closed_loop(max3)" in hyps_store:
        print("\n[Error Transition: C vs D' (max3)]")
        print(json.dumps(compute_error_transitions(ref_texts_store, hyps_store["C. open_merge"], hyps_store["D'. closed_loop(max3)"]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
