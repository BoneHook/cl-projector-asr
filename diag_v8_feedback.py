#!/usr/bin/env python3
"""
v8 零重训双项机制诊断脚本（直接读取 Drive 已保存的 checkpoints_v8_30000/）：
1. 诊断一（纯 JSONL，2 秒）：
   - 按 utt_id 逐句比对 C_v3 (preds_open_merge.jsonl) 与 D1_v3 (preds_closed_loop_scorer_only.jsonl) 的有序 group_sizes；
   - 统计完全一致句子占比、逐位置边界一致率、各类组模式（如 [2,2,1] vs [2,1,2] vs [1,2,2]）占比；
   - 拆分“边界完全一致子集” vs “边界不同子集”上 D1 − C 的 S / D / I 差值。
2. 诊断二（冻结 D1_v3 权重反事实干预，约 30 秒）：
   - 用同一份冻结的 D1_v3 权重（tau=0.55）在同一批 Dev 样本上分别运行：
     (a) 真实历史 LLM 隐状态反馈 (true_fb)
     (b) 强制置零反馈 (zero_fb)
   - 直接统计：有多少内部决策步翻转了 0/1 发射决定、|Δprob| 均值/P95/最大值、多少句改变了 group_sizes，以及 Dev50 CER / S / D / I 变化。
"""
import json
import os
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

import torch

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from metrics import compute_streaming_metrics, levenshtein_align, normalize_zh_text

DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/cl_projector_asr"))
CKPT_DIR = DRIVE_ROOT / "checkpoints_v8_30000"
CACHE_DIR = Path(os.environ.get("CACHE_DIR", "/content/data/cache_v8_30000"))
SYNC_TAR = DRIVE_ROOT / "cache_v8_30000.tar"
LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
TAU = float(os.environ.get("TAU", "0.55"))
N_DEV = int(os.environ.get("N_DEV", "50"))


def diag1_compare_preds():
    print("=" * 100)
    print("[DIAG 1] Ordered group_sizes comparison: C_v3 (open_merge) vs D1_v3 (closed_loop_scorer_only)")
    print("=" * 100)
    pc = CKPT_DIR / "preds_open_merge.jsonl"
    pd = CKPT_DIR / "preds_closed_loop_scorer_only.jsonl"
    rc = {r["utt_id"]: r for r in map(json.loads, pc.read_text(encoding="utf-8").splitlines()) if r}
    rd = {r["utt_id"]: r for r in map(json.loads, pd.read_text(encoding="utf-8").splitlines()) if r}
    ids = sorted(set(rc) & set(rd))
    assert len(ids) == len(rc) == len(rd), f"utt_id mismatch: {len(ids)} vs {len(rc)} / {len(rd)}"

    same_ids, diff_ids = [], []
    same_len_diff_order = 0
    diff_len = 0
    c_grp_cnt = Counter()
    d_grp_cnt = Counter()

    # 检查是否存在连续的 1（例如 [1, 1, ...]）或 3/4
    for u in ids:
        gc = rc[u]["group_sizes"]
        gd = rd[u]["group_sizes"]
        c_grp_cnt.update(gc)
        d_grp_cnt.update(gd)
        if gc == gd:
            same_ids.append(u)
        else:
            diff_ids.append(u)
            if len(gc) == len(gd):
                same_len_diff_order += 1
            else:
                diff_len += 1

    print(f"Total utterances: {len(ids)}")
    print(f"  Identical ordered group_sizes : {len(same_ids):4d} / {len(ids)} ({100.0 * len(same_ids) / len(ids):.2f}%)")
    print(f"  Different ordered group_sizes : {len(diff_ids):4d} / {len(ids)} ({100.0 * len(diff_ids) / len(ids):.2f}%)")
    print(f"    - Same #groups, diff order  : {same_len_diff_order:4d}")
    print(f"    - Different #groups         : {diff_len:4d}")
    print(f"  Group size hist C_v3          : {dict(sorted(c_grp_cnt.items()))}")
    print(f"  Group size hist D1_v3         : {dict(sorted(d_grp_cnt.items()))}")

    # 抽样打印前 5 条整句 group_sizes（以及若有差异，打印前 5 条差异句）
    print("\n  Sample ordered group_sizes (first 3 utterances):")
    for u in ids[:3]:
        print(f"    {u}: C={rc[u]['group_sizes']} | D1={rd[u]['group_sizes']}")
    if diff_ids:
        print(f"\n  Sample DIFF utterances (first 5 of {len(diff_ids)}):")
        for u in diff_ids[:5]:
            print(f"    {u}: C={rc[u]['group_sizes']} | D1={rd[u]['group_sizes']}")

    # 在“边界完全一致子集” vs “边界不同子集”上分别拆算 S/D/I 差值
    for label, sub in [("Same-Boundary Subset", same_ids), ("Diff-Boundary Subset", diff_ids)]:
        if not sub:
            continue
        mc = compute_streaming_metrics([rc[u]["chunk_texts"] for u in sub], [rc[u]["hyp"] for u in sub])
        md = compute_streaming_metrics([rd[u]["chunk_texts"] for u in sub], [rd[u]["hyp"] for u in sub])
        print(
            f"\n  [{label} (N={len(sub)}, chars={mc['total_ref_chars']})]"
            f"\n    C_v3 : CER={mc['cer']:.3f}% | S={mc['sub_cnt']} D={mc['del_cnt']} I={mc['ins_cnt']}"
            f"\n    D1_v3: CER={md['cer']:.3f}% | S={md['sub_cnt']} D={md['del_cnt']} I={md['ins_cnt']}"
            f"\n    D1-C : dCER={md['cer'] - mc['cer']:+.3f} pp | dS={md['sub_cnt'] - mc['sub_cnt']:+d} "
            f"dD={md['del_cnt'] - mc['del_cnt']:+d} dI={md['ins_cnt'] - mc['ins_cnt']:+d}"
        )


def _group_sizes_to_emit_mask(gs: List[int]) -> List[int]:
    mask = []
    for g in gs:
        mask.extend([0] * (g - 1) + [1])
    return mask


def diag1b_fixed2_baseline_and_rate_floor():
    """
    1. 从真实缓存读取每块帧数 T_c -> 2x 步数 M_c = ceil(T_c / 2)，构造固定两步一组基线（块尾收余数），
       直接计算 C_v3、D1_v3 相对固定基线的整句一致率与逐内部步发射位置一致率；
    2. 精确计算当前语料在 max_group_size=4 (以及 max_group_size=5) + 块末强制发射下的理论最低 token 率下限。
    """
    print("\n" + "=" * 100)
    print("[DIAG 1B] Fixed-2-Step Baseline Agreement & Empirical Minimum Achievable Token Rate Floor")
    print("=" * 100)

    if not (CACHE_DIR / "test.jsonl").exists() and SYNC_TAR.exists():
        print(f"[Resume] Restoring {CACHE_DIR} from {SYNC_TAR} -> {CACHE_DIR.parent} ...")
        CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(SYNC_TAR, "r") as tf:
            tf.extractall(CACHE_DIR.parent)

    pc = CKPT_DIR / "preds_open_merge.jsonl"
    pd = CKPT_DIR / "preds_closed_loop_scorer_only.jsonl"
    rc = {r["utt_id"]: r for r in map(json.loads, pc.read_text(encoding="utf-8").splitlines()) if r}
    rd = {r["utt_id"]: r for r in map(json.loads, pd.read_text(encoding="utf-8").splitlines()) if r}

    test_mf = CACHE_DIR / "test.jsonl"
    assert test_mf.exists(), f"Missing {test_mf}"
    test_recs = [json.loads(l) for l in test_mf.read_text(encoding="utf-8").splitlines() if l.strip()]

    c_exact_utt = d_exact_utt = 0
    c_step_match = d_step_match = tot_steps = 0
    c_int_match = d_int_match = tot_int_steps = 0

    tot_frames = 0
    min_tok_g4 = 0
    min_tok_g5 = 0
    fixed2_tok = 0

    for rec in test_recs:
        uid = rec["utt_id"]
        chunks = torch.load(rec["feat_path"], map_location="cpu", weights_only=False)
        fixed2_gs: List[int] = []
        chunk_end_mask: List[bool] = []

        for ch in chunks:
            T_c = int(ch.size(0))
            if T_c == 0:
                continue
            M_c = (T_c + 1) // 2
            tot_frames += T_c
            min_tok_g4 += (M_c + 3) // 4   # ceil(M_c / 4) == ceil(T_c / 8)
            min_tok_g5 += (M_c + 4) // 5   # 若 max_group_size=5，10 帧块可压到 1 token
            # 固定每两步合并 + 块尾收余数 (例: M_c=5 -> [2, 2, 1])
            q, rem = divmod(M_c, 2)
            gs_c = [2] * q + ([1] if rem else [])
            fixed2_gs.extend(gs_c)
            fixed2_tok += len(gs_c)
            chunk_end_mask.extend([False] * (M_c - 1) + [True])

        f_mask = _group_sizes_to_emit_mask(fixed2_gs)
        if uid in rc and uid in rd:
            gc = rc[uid]["group_sizes"]
            gd = rd[uid]["group_sizes"]
            if gc == fixed2_gs:
                c_exact_utt += 1
            if gd == fixed2_gs:
                d_exact_utt += 1
            cm = _group_sizes_to_emit_mask(gc)
            dm = _group_sizes_to_emit_mask(gd)
            if len(cm) == len(f_mask) and len(dm) == len(f_mask):
                for idx, is_end in enumerate(chunk_end_mask):
                    tot_steps += 1
                    c_step_match += int(cm[idx] == f_mask[idx])
                    d_step_match += int(dm[idx] == f_mask[idx])
                    if not is_end:
                        tot_int_steps += 1
                        c_int_match += int(cm[idx] == f_mask[idx])
                        d_int_match += int(dm[idx] == f_mask[idx])

    n_u = len(test_recs)
    print(f"Test1000 vs Deterministic Fixed-2-Step Baseline (per-chunk [2,2,...,rem]):")
    print(f"  C_v3  exact utterance match : {c_exact_utt:4d} / {n_u} ({100.0 * c_exact_utt / n_u:.2f}%)")
    print(f"  D1_v3 exact utterance match : {d_exact_utt:4d} / {n_u} ({100.0 * d_exact_utt / n_u:.2f}%)")
    print(f"  C_v3  non-chunk-end step agreement : {c_int_match} / {tot_int_steps} ({100.0 * c_int_match / max(tot_int_steps, 1):.2f}%)")
    print(f"  D1_v3 non-chunk-end step agreement : {d_int_match} / {tot_int_steps} ({100.0 * d_int_match / max(tot_int_steps, 1):.2f}%)")
    print(f"\nEmpirical Token Rate Bounds on Test1000 (total_frames={tot_frames}):")
    print(f"  Fixed-2-step baseline rate         : {fixed2_tok / tot_frames:.4f} ({tot_frames / fixed2_tok:.2f}x)")
    print(f"  Min achievable rate (G_max=4)      : {min_tok_g4 / tot_frames:.4f} ({tot_frames / min_tok_g4:.2f}x)  [sum ceil(T_c/8) / sum T_c]")
    print(f"  Min achievable rate (G_max=5)      : {min_tok_g5 / tot_frames:.4f} ({tot_frames / min_tok_g5:.2f}x)  [if max_group_size=5]")


@torch.no_grad()
def diag2_counterfactual_d1():
    print("\n" + "=" * 100)
    print(f"[DIAG 2] Counterfactual on Frozen D1_v3 (Dev{N_DEV}, tau={TAU}): True LLM Feedback vs Zeroed Feedback")
    print("=" * 100)

    if not (CACHE_DIR / "dev.jsonl").exists() and SYNC_TAR.exists():
        print(f"[Resume] Restoring {CACHE_DIR} from {SYNC_TAR} -> {CACHE_DIR.parent} ...")
        CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(SYNC_TAR, "r") as tf:
            tf.extractall(CACHE_DIR.parent)

    from streaming_asr_model import StreamingSpeechLLM
    from train_eval import CachedChunkDataset, get_precision_config, load_checkpoint, load_llm_with_lora

    amp_dtype, _ = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(LLM_NAME, amp_dtype=amp_dtype, use_4bit=False)
    dev_ds = CachedChunkDataset(str(CACHE_DIR / "dev.jsonl"), tokenizer)
    d_enc = dev_ds[0]["d_enc"]

    model = StreamingSpeechLLM(
        llm=llm,
        d_enc=d_enc,
        d_proj=512,
        eoc_token_id=eoc_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        projector_mode="closed_loop_scorer_only",
        downsample_rate=4,
        target_rate=0.3046,
        budget_lambda=10.0,
        feedback_dropout=0.0,
    )
    device = next(model.llm.parameters()).device
    model.projector.to(device=device, dtype=torch.float32)
    load_checkpoint(model, str(CKPT_DIR / "closed_loop_scorer_only"), tag="best", device=device)
    model.eval()

    prompt_ids = torch.tensor(
        tokenizer.encode("请将以下流式语音逐块转写为中文文本：", add_special_tokens=False),
        dtype=torch.long,
    )
    n_eval = min(len(dev_ds), N_DEV)

    # 1. 精确逐步测量内部决策步（排除块末强制发射步）在 true_fb vs zero_fb 下的概率变化与翻转数
    proj = model.projector
    proj_dtype = next(proj.parameters()).dtype
    text_batch = [dev_ds[i]["text_chunks"] for i in range(n_eval)]
    fb_tables = model._precompute_text_hidden_table(prompt_ids, text_batch, device)
    prompt_len = prompt_ids.numel()

    internal_steps = 0
    internal_steps_with_nonzero_fb = 0
    flipped_decisions = 0
    prob_diffs: List[float] = []
    prob_true_by_len: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}

    for i in range(n_eval):
        item = dev_ds[i]
        conv_state = proj.causal_conv.init_buf(device, proj_dtype)
        committed = 0
        for c, h_c in enumerate(item["encoder_chunks"]):
            is_final = (c == len(item["encoder_chunks"]) - 1)
            h_c = h_c.to(device=device, dtype=proj_dtype)
            u_seq, _, conv_state = proj.causal_conv.forward_chunk_single(
                h_c, conv_state, is_final=is_final, flush_chunk=True
            )
            if committed > 0:
                true_fb = fb_tables[i, prompt_len + committed - 1, :].to(dtype=proj_dtype).unsqueeze(0)
                has_fb = True
            else:
                true_fb = torch.zeros((1, model.d_llm), device=device, dtype=proj_dtype)
                has_fb = False
            zero_fb = torch.zeros((1, model.d_llm), device=device, dtype=proj_dtype)

            fb_t_vec = proj.fb_proj(true_fb)[0]
            fb_z_vec = proj.fb_proj(zero_fb)[0]

            # 在相同 cur_grp_len 轨迹下对比每一步打分器输出（同时跟踪 true 轨迹的 cur_grp_len）
            cur_len = 0
            M = u_seq.size(0)
            for t in range(M):
                u_t = u_seq[t]
                cur_len += 1
                is_chunk_end = (t == M - 1)
                len_vec = proj.len_emb(torch.tensor(min(cur_len, proj.max_group_size), dtype=torch.long, device=device))

                p_true = float(torch.sigmoid(proj.scorer_fc2(torch.nn.functional.gelu(proj.scorer_fc1(torch.cat([u_t, len_vec, fb_t_vec], dim=-1))))).item())
                p_zero = float(torch.sigmoid(proj.scorer_fc2(torch.nn.functional.gelu(proj.scorer_fc1(torch.cat([u_t, len_vec, fb_z_vec], dim=-1))))).item())

                if not is_chunk_end and cur_len < proj.max_group_size:
                    internal_steps += 1
                    prob_true_by_len[cur_len].append(p_true)
                    if has_fb:
                        internal_steps_with_nonzero_fb += 1
                        prob_diffs.append(abs(p_true - p_zero))
                        if (p_true >= TAU) != (p_zero >= TAU):
                            flipped_decisions += 1

                if p_true >= TAU or cur_len >= proj.max_group_size or is_chunk_end:
                    cur_len = 0

            committed += item["text_chunks"][c].numel()

    prob_diffs.sort()
    mean_dp = sum(prob_diffs) / max(len(prob_diffs), 1)
    p95_dp = prob_diffs[int(0.95 * len(prob_diffs))] if prob_diffs else 0.0
    max_dp = prob_diffs[-1] if prob_diffs else 0.0

    print(f"Internal decision steps (excl. chunk-end): {internal_steps} (with nonzero history fb: {internal_steps_with_nonzero_fb})")
    print(f"  Emit decision flips (true_fb vs zero_fb) at tau={TAU}: {flipped_decisions} / {internal_steps_with_nonzero_fb} ({100.0 * flipped_decisions / max(internal_steps_with_nonzero_fb, 1):.2f}%)")
    print(f"  |prob(true_fb) - prob(zero_fb)| : mean={mean_dp:.4f}, p95={p95_dp:.4f}, max={max_dp:.4f}")
    for k in (1, 2):
        vals = prob_true_by_len[k]
        if vals:
            sv = sorted(vals)
            print(f"  prob_true when cur_grp_len={k} (n={len(vals)}): min={sv[0]:.4f}, median={sv[len(sv)//2]:.4f}, max={sv[-1]:.4f}")

    # 2. 端到端流式推理对比：真实反馈 vs 置零反馈
    def run_dev_eval(zero_feedback: bool):
        orig_use_fb = proj.use_llm_feedback
        # 若 zero_feedback=True，通过 hook 把传入 forward_chunk 的 llm_fb 强制置零（不改模型权重）
        orig_fc = proj.forward_chunk
        if zero_feedback:
            def wrapped_fc(h_chunk, llm_fb, state, chunk_lens=None, is_final=False, emit_threshold=0.5):
                z_fb = torch.zeros_like(llm_fb) if llm_fb is not None else None
                return orig_fc(h_chunk, z_fb, state, chunk_lens=chunk_lens, is_final=is_final, emit_threshold=emit_threshold)
            proj.forward_chunk = wrapped_fc
        try:
            ref_chunks, hyps, grp_seqs = [], [], []
            for idx in range(n_eval):
                item = dev_ds[idx]
                res = model.generate_streaming(
                    prompt_ids=prompt_ids,
                    encoder_chunks=item["encoder_chunks"],
                    max_new_tokens_per_chunk=8,
                    emit_threshold=TAU,
                )
                ref_chunks.append(item["chunk_texts_str"])
                hyps.append(tokenizer.decode(res["generated_ids"], skip_special_tokens=True))
                grp_seqs.append(res["group_sizes"])
            m = compute_streaming_metrics(ref_chunks, hyps)
            return m, grp_seqs
        finally:
            proj.forward_chunk = orig_fc
            proj.use_llm_feedback = orig_use_fb

    m_true, g_true = run_dev_eval(zero_feedback=False)
    m_zero, g_zero = run_dev_eval(zero_feedback=True)
    utt_changed = sum(a != b for a, b in zip(g_true, g_zero))
    print(f"\n  End-to-End Streaming Dev{n_eval} (same frozen D1_v3 weights, tau={TAU}):")
    print(f"    Utterances with changed group_sizes : {utt_changed} / {n_eval} ({100.0 * utt_changed / n_eval:.1f}%)")
    print(f"    True Feedback : CER={m_true['cer']:.3f}% | S={m_true['sub_cnt']} D={m_true['del_cnt']} I={m_true['ins_cnt']}")
    print(f"    Zero Feedback : CER={m_zero['cer']:.3f}% | S={m_zero['sub_cnt']} D={m_zero['del_cnt']} I={m_zero['ins_cnt']}")
    print(f"    Delta (T - Z) : dCER={m_true['cer'] - m_zero['cer']:+.3f} pp")


if __name__ == "__main__":
    diag1_compare_preds()
    diag1b_fixed2_baseline_and_rate_floor()
    diag2_counterfactual_d1()
