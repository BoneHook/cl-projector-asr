import argparse
import json
import math
import os
import random
import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import (
    LoraConfig,
    get_peft_model,
    load_peft_weights,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)

from metrics import compute_streaming_metrics, compute_wait_stats
from streaming_asr_model import StreamingSpeechLLM


class CachedChunkDataset(Dataset):
    def __init__(self, manifest_path: str, tokenizer):
        self.records: List[Dict] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        chunks = torch.load(rec["feat_path"], map_location="cpu")
        text_chunks = [
            torch.tensor(
                self.tokenizer.encode(t, add_special_tokens=False),
                dtype=torch.long,
            )
            for t in rec["chunk_texts"]
        ]
        return {
            "utt_id": rec["utt_id"],
            "encoder_chunks": chunks,
            "text_chunks": text_chunks,
            "chunk_texts_str": rec["chunk_texts"],
            "text": rec["text"],
            "d_enc": rec["d_enc"],
        }


def collate_fn(batch: List[Dict]) -> Dict:
    return {
        "utt_ids": [b["utt_id"] for b in batch],
        "encoder_chunks_batch": [b["encoder_chunks"] for b in batch],
        "text_chunks_batch": [b["text_chunks"] for b in batch],
        "chunk_texts_str_batch": [b["chunk_texts_str"] for b in batch],
        "texts": [b["text"] for b in batch],
    }


def get_precision_config():
    """自动适配 T4 (fp16) vs L4/A100 (bf16)"""
    if not torch.cuda.is_available():
        return torch.float32, False
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        print(f"[Precision] Detected Ampere/Ada GPU (sm_{major}x) -> using bf16")
        return torch.bfloat16, False
    else:
        print(f"[Precision] Detected Turing GPU (sm_{major}x, e.g., T4) -> using fp16 + GradScaler")
        return torch.float16, True


LORA_TARGET_PRESETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all_linear": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def load_llm_with_lora(
    llm_name: str,
    amp_dtype: torch.dtype,
    use_4bit: bool = False,
    lora_r: int = 16,
    lora_targets: str = "attn",
):
    tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=amp_dtype,
            bnb_4bit_use_double_quant=True,
        )
        llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        llm = prepare_model_for_kbit_training(llm)
    else:
        llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            dtype=amp_dtype,
            device_map="auto",
            trust_remote_code=True,
        )

    target_modules = LORA_TARGET_PRESETS[lora_targets]
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(llm, lora_cfg)
    print(f"[LoRA] targets={lora_targets} ({target_modules}), r={lora_r}")
    llm.print_trainable_parameters()

    # 使用高频自然分隔符 '\n' 作为 chunk 结束符 <EOC>
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    eoc_id = newline_ids[0] if len(newline_ids) > 0 else tokenizer.eos_token_id
    return llm, tokenizer, int(eoc_id)


def save_checkpoint(model: StreamingSpeechLLM, save_dir: str, tag: str):
    os.makedirs(save_dir, exist_ok=True)
    proj_path = os.path.join(save_dir, f"projector_{tag}.pt")
    torch.save(model.projector.state_dict(), proj_path)
    lora_dir = os.path.join(save_dir, f"lora_{tag}")
    model.llm.save_pretrained(lora_dir)
    print(f"[Checkpoint] Saved projector + LoRA to {save_dir} ({tag})")


def load_checkpoint(model: StreamingSpeechLLM, save_dir: str, tag: str, device: torch.device):
    """成对恢复同一轮次的 Projector 与 LoRA 权重（彻底修复 v3 只加载 projector_best 的错配问题）"""
    proj_path = os.path.join(save_dir, f"projector_{tag}.pt")
    lora_dir = os.path.join(save_dir, f"lora_{tag}")
    if os.path.exists(proj_path):
        model.projector.load_state_dict(torch.load(proj_path, map_location=device))
        print(f"[Load] Restored projector from {proj_path}")
    if os.path.exists(lora_dir):
        lora_weights = load_peft_weights(lora_dir, device=str(device))
        set_peft_model_state_dict(model.llm, lora_weights)
        print(f"[Load] Restored matching LoRA weights from {lora_dir}")


@torch.no_grad()
def calibrate_threshold_on_dev(
    model: StreamingSpeechLLM,
    dev_ds: CachedChunkDataset,
    prompt_ids: torch.Tensor,
    target_rate: float = 0.2797,
    n_calib: int = 50,
) -> float:
    """
    在 Dev50 上按【实测发射率】校准动态合并阈值 tau，确保 Config C 与 Config D
    在 Test 评测时拥有与 Config A (0.2797) 严格对齐的实际 token 预算。
    """
    if model.projector_mode not in ("open_merge", "closed_loop_scorer_only", "closed_loop_merge"):
        return 0.5
    model.eval()
    device = next(model.projector.parameters()).device
    proj_dtype = next(model.projector.parameters()).dtype
    n = min(len(dev_ds), n_calib)

    # 预先缓存 Dev50 的文本前缀隐状态用于快速扫描（几秒内完成）
    use_fb = model.projector_mode in ("closed_loop_scorer_only", "closed_loop_merge")
    fb_tables = None
    if use_fb:
        text_batch = [dev_ds[i]["text_chunks"] for i in range(n)]
        fb_tables = model._precompute_text_hidden_table(prompt_ids, text_batch, device)

    prompt_len = prompt_ids.numel()
    scan_results = []
    for tau in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        tot_frames = 0
        tot_tokens = 0
        for i in range(n):
            item = dev_ds[i]
            state = model.projector.init_state(1, device=device, dtype=proj_dtype)
            cur_fb = torch.zeros((1, model.d_llm), device=device, dtype=proj_dtype)
            committed = 0
            pending = 0
            chunks = item["encoder_chunks"]
            t_chunks = item["text_chunks"]
            for c, h_c in enumerate(chunks):
                is_final = (c == len(chunks) - 1)
                h_c = h_c.to(device=device, dtype=proj_dtype)
                tot_frames += h_c.size(0)
                emitted, _, state, _ = model.projector.forward_chunk(
                    h_c.unsqueeze(0),
                    llm_fb=cur_fb if use_fb else None,
                    state=state,
                    is_final=is_final,
                    emit_threshold=tau,
                )
                k_c = emitted[0].size(0)
                tot_tokens += k_c
                pending += t_chunks[c].numel()
                if (k_c > 0 or is_final) and pending > 0:
                    committed += pending
                    pending = 0
                    if fb_tables is not None:
                        cur_fb = fb_tables[i, prompt_len + committed - 1, :].to(dtype=proj_dtype).unsqueeze(0)
        emp_rate = tot_tokens / max(tot_frames, 1)
        scan_results.append((abs(emp_rate - target_rate), tau, emp_rate))

    scan_results.sort(key=lambda x: x[0])
    top_candidates = [tau for _, tau, _ in scan_results[:2]]

    # 用模型自行流式解码（真实历史反馈，非参考文本前缀）核验前 2 个候选阈值在 Dev 上的实测发射率
    best_tau = top_candidates[0]
    best_gap = 999.0
    best_real_rate = 0.0
    for tau in top_candidates:
        tot_f = 0
        tot_t = 0
        for i in range(n):
            item = dev_ds[i]
            res = model.generate_streaming(
                prompt_ids=prompt_ids,
                encoder_chunks=item["encoder_chunks"],
                max_new_tokens_per_chunk=8,
                emit_threshold=tau,
            )
            tot_f += res["total_frames"]
            tot_t += res["total_emitted_tokens"]
        real_rate = tot_t / max(tot_f, 1)
        gap = abs(real_rate - target_rate)
        print(f"  [Calib Verify] tau={tau:.2f} -> real_streaming Dev{n} rate={real_rate:.4f} (gap={gap:.4f})")
        if gap < best_gap:
            best_gap = gap
            best_tau = tau
            best_real_rate = real_rate

    print(
        f"[Calib] Selected emit_threshold={best_tau:.2f} on Dev{n} "
        f"(target_rate={target_rate:.4f}, real_streaming_rate={best_real_rate:.4f}, gap={best_gap:.4f})"
    )
    return best_tau


@torch.no_grad()
def evaluate_streaming(
    model: StreamingSpeechLLM,
    dataset: CachedChunkDataset,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_eval_samples: int = 100,
    frame_sec: float = 0.06,
    emit_threshold: float = 0.5,
    save_preds_path: str = "",
) -> Dict:
    model.eval()
    n_eval = min(len(dataset), max_eval_samples) if max_eval_samples > 0 else len(dataset)

    ref_chunks_list: List[List[str]] = []
    hyp_texts: List[str] = []
    pred_records: List[Dict] = []
    total_frames = 0
    total_tokens = 0
    total_chunks = 0
    skipped_chunks = 0
    all_wait_steps: List[int] = []
    group_hist = {1: 0, 2: 0, 3: 0, 4: 0}

    t0 = time.time()
    for idx in tqdm(range(n_eval), desc="Streaming Eval"):
        item = dataset[idx]
        res = model.generate_streaming(
            prompt_ids=prompt_ids,
            encoder_chunks=item["encoder_chunks"],
            max_new_tokens_per_chunk=8,
            emit_threshold=emit_threshold,
        )
        hyp = tokenizer.decode(res["generated_ids"], skip_special_tokens=True)
        ref_chunks_list.append(item["chunk_texts_str"])
        hyp_texts.append(hyp)
        if save_preds_path:
            chunk_hyps = [
                tokenizer.decode(c_ids, skip_special_tokens=True)
                for c_ids in res["chunk_generated_ids"]
            ]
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

        total_frames += res["total_frames"]
        total_tokens += res["total_emitted_tokens"]
        total_chunks += res["num_chunks"]
        skipped_chunks += res["skipped_chunks"]
        all_wait_steps.extend(res["wait_steps"])
        for g in res["group_sizes"]:
            g_clamped = min(max(g, 1), 4)
            group_hist[g_clamped] += 1

    if save_preds_path:
        os.makedirs(os.path.dirname(save_preds_path), exist_ok=True)
        with open(save_preds_path, "w", encoding="utf-8") as pf:
            for rec in pred_records:
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Saved] Per-utterance predictions written to {save_preds_path}")

    elapsed = time.time() - t0
    total_audio_sec = total_frames * frame_sec
    decode_rtf = elapsed / max(total_audio_sec, 1e-6)

    metrics = compute_streaming_metrics(ref_chunks_list, hyp_texts)
    wait_stats = compute_wait_stats(all_wait_steps, step_ms=frame_sec * 2.0 * 1000.0)
    total_groups = max(sum(group_hist.values()), 1)
    group_pct = {f"grp_{k}_pct": round(100.0 * v / total_groups, 1) for k, v in group_hist.items()}

    metrics.update(wait_stats)
    metrics.update(group_pct)
    metrics.update(
        {
            "avg_token_rate": round(total_tokens / max(total_frames, 1), 4),
            "compression_ratio": round(total_frames / max(total_tokens, 1), 2),
            "silence_skip_rate": round(100.0 * skipped_chunks / max(total_chunks, 1), 2),
            "decode_rtf": round(decode_rtf, 3),
            "eval_samples": n_eval,
            "eval_sec_per_utt": round(elapsed / max(n_eval, 1), 3),
        }
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument(
        "--mode",
        type=str,
        default="closed_loop_merge",
        choices=[
            "fixed",
            "stateful_fixed_merge",
            "stateful_fixed_merge_no_history",
            "open_merge",
            "closed_loop_scorer_only",
            "closed_loop_merge",
        ],
    )
    parser.add_argument("--d_proj", type=int, default=512)
    parser.add_argument("--downsample_rate", type=int, default=4)
    # 公平预算对齐 Config A (fixed) 的实测帧级 token rate = 0.2797 (3.58x)
    parser.add_argument("--target_rate", type=float, default=0.2797)
    parser.add_argument("--budget_lambda", type=float, default=10.0)
    parser.add_argument("--feedback_dropout", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr_proj", type=float, default=1e-3)
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_schedule", type=str, default="constant", choices=["constant", "cosine"])
    parser.add_argument("--warmup_ratio", type=float, default=0.0)
    parser.add_argument("--lora_targets", type=str, default="attn", choices=["attn", "all_linear"])
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--max_eval_samples", type=int, default=100)
    parser.add_argument("--eval_only_dir", type=str, default="", help="Only evaluate an existing checkpoint dir (projector_best + lora_best)")
    args = parser.parse_args()

    # 固定随机种子，确保 C / D_scorer_only / D_full 拥有完全一致的训练数据顺序与初始化控制
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    amp_dtype, use_scaler = get_precision_config()
    llm, tokenizer, eoc_id = load_llm_with_lora(
        args.llm_name,
        amp_dtype=amp_dtype,
        use_4bit=args.use_4bit,
        lora_r=args.lora_r,
        lora_targets=args.lora_targets,
    )

    train_ds = CachedChunkDataset(os.path.join(args.cache_dir, "train.jsonl"), tokenizer)
    dev_ds = CachedChunkDataset(os.path.join(args.cache_dir, "dev.jsonl"), tokenizer)
    test_ds = CachedChunkDataset(os.path.join(args.cache_dir, "test.jsonl"), tokenizer)
    d_enc = train_ds[0]["d_enc"]

    model = StreamingSpeechLLM(
        llm=llm,
        d_enc=d_enc,
        d_proj=args.d_proj,
        eoc_token_id=eoc_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        projector_mode=args.mode,
        downsample_rate=args.downsample_rate,
        target_rate=args.target_rate,
        budget_lambda=args.budget_lambda,
        feedback_dropout=args.feedback_dropout,
    )
    device = next(model.llm.parameters()).device
    model.projector.to(device=device, dtype=torch.float32)

    prompt_text = "请将以下流式语音逐块转写为中文文本："
    prompt_ids = torch.tensor(
        tokenizer.encode(prompt_text, add_special_tokens=False), dtype=torch.long
    )

    # 支持直接成对恢复已有 checkpoint 做复现评测（例如 Config A 复现检查）
    if args.eval_only_dir:
        load_checkpoint(model, args.eval_only_dir, tag="best", device=device)
        dev50 = evaluate_streaming(model, dev_ds, tokenizer, prompt_ids, max_eval_samples=50)
        test_m = evaluate_streaming(model, test_ds, tokenizer, prompt_ids, max_eval_samples=args.max_eval_samples)
        print(f"\n[Eval-Only Dev50 ({args.mode})]: {json.dumps(dev50, ensure_ascii=False)}")
        print(f"[Eval-Only Test ({args.mode})]: {json.dumps(test_m, indent=2, ensure_ascii=False)}")
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, f"results_{args.mode}.json"), "w", encoding="utf-8") as f:
            json.dump({"dev50": dev50, "test": test_m}, f, indent=2, ensure_ascii=False)
        return

    optimizer = torch.optim.AdamW(
        [
            {"params": model.projector.parameters(), "lr": args.lr_proj},
            {"params": [p for p in model.llm.parameters() if p.requires_grad], "lr": args.lr_lora},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_fn,
    )

    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = None
    if args.lr_schedule == "cosine":
        warmup_steps = int(total_opt_steps * max(0.0, args.warmup_ratio))
        if warmup_steps > 0:
            min_lr_ratio = 0.05  # decay smoothly to 5% of initial LR

            def lr_lambda(current_step: int) -> float:
                if current_step < warmup_steps:
                    return float(current_step + 1) / float(max(1, warmup_steps))
                progress = float(current_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
                progress = min(1.0, max(0.0, progress))
                return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            print(
                f"[LR] Using Warmup+Cosine (total_steps={total_opt_steps}, "
                f"warmup_steps={warmup_steps}, min_lr_ratio={min_lr_ratio})"
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_opt_steps, eta_min=1e-5
            )
            print(f"[LR] Using CosineAnnealingLR (T_max={total_opt_steps}, eta_min=1e-5)")
    else:
        print(f"[LR] Using constant LR (lr_proj={args.lr_proj}, lr_lora={args.lr_lora})")

    best_cer = 999.0
    start_epoch = 1
    mode_save_dir = os.path.join(args.save_dir, args.mode)
    os.makedirs(mode_save_dir, exist_ok=True)
    latest_ptr_path = os.path.join(mode_save_dir, "latest_ptr.json")
    if os.path.exists(latest_ptr_path):
        ptr = json.loads(open(latest_ptr_path, encoding="utf-8").read())
        ep_dir = os.path.join(mode_save_dir, ptr["dir"])
        st_path = os.path.join(ep_dir, "train_state.pt")
        if os.path.exists(st_path) and os.path.exists(os.path.join(ep_dir, "projector_snap.pt")):
            st = torch.load(st_path, map_location="cpu", weights_only=False)
            last_ep = int(st.get("epoch", 0))
            best_cer = float(st.get("best_cer", 999.0))
            if last_ep >= 1:
                load_checkpoint(model, ep_dir, tag="snap", device=device)
                optimizer.load_state_dict(st["optimizer_state_dict"])
                if st.get("scaler_state_dict") is not None:
                    scaler.load_state_dict(st["scaler_state_dict"])
                if scheduler is not None and st.get("scheduler_state_dict") is not None:
                    scheduler.load_state_dict(st["scheduler_state_dict"])
                if st.get("py_rng_state") is not None:
                    random.setstate(st["py_rng_state"])
                if st.get("torch_rng_state") is not None:
                    torch.set_rng_state(st["torch_rng_state"])
                if torch.cuda.is_available() and st.get("cuda_rng_state") is not None:
                    torch.cuda.set_rng_state_all(st["cuda_rng_state"])
                if st.get("loader_gen_state") is not None:
                    g.set_state(st["loader_gen_state"])
                start_epoch = last_ep + 1
                print(
                    f"[Resume] Atomic snapshot restored from {ptr['dir']} "
                    f"(epoch={last_ep}, best_cer={best_cer:.3f}, AdamW+Scaler+RNG+DataLoader), "
                    f"resuming epoch {start_epoch}/{args.epochs}"
                )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[{args.mode}] Epoch {epoch}/{args.epochs}")

        for step, batch in enumerate(pbar, start=1):
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=amp_dtype):
                out = model(
                    prompt_ids=prompt_ids,
                    encoder_chunks_batch=batch["encoder_chunks_batch"],
                    text_chunks_batch=batch["text_chunks_batch"],
                )
                loss = out["loss"] / args.grad_accum

            scaler.scale(loss).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()

            running_loss += float(out["loss"].item())
            pbar.set_postfix(
                loss=f"{running_loss / step:.3f}",
                asr=f"{float(out['loss_asr']):.3f}",
                rate=f"{float(out['token_rate']):.3f}",
            )

        if args.epochs <= 4 or epoch == args.epochs or epoch % 2 == 0:
            dev_metrics = evaluate_streaming(
                model, dev_ds, tokenizer, prompt_ids, max_eval_samples=50
            )
            print(f"\n[Epoch {epoch} Dev50 ({args.mode})]: {json.dumps(dev_metrics, ensure_ascii=False)}")
            if dev_metrics["cer"] < best_cer:
                best_cer = dev_metrics["cer"]
                save_checkpoint(model, mode_save_dir, tag="best")

        # 每轮写入独立快照目录 epoch_XX/，全部落盘后再原子切换唯一 latest_ptr.json 指针（零串轮窗口！）
        ep_dir_name = f"epoch_{epoch:02d}"
        ep_dir = os.path.join(mode_save_dir, ep_dir_name)
        os.makedirs(ep_dir, exist_ok=True)
        save_checkpoint(model, ep_dir, tag="snap")
        torch.save(
            {
                "epoch": epoch,
                "best_cer": best_cer,
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "py_rng_state": random.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "loader_gen_state": g.get_state(),
            },
            os.path.join(ep_dir, "train_state.pt"),
        )
        tmp_ptr = latest_ptr_path + ".tmp"
        with open(tmp_ptr, "w", encoding="utf-8") as pf:
            json.dump({"epoch": epoch, "dir": ep_dir_name}, pf)
        os.replace(tmp_ptr, latest_ptr_path)

        # 指针切换成功后清理两轮前的旧快照，避免 Drive 空间膨胀
        old_ep_dir = os.path.join(mode_save_dir, f"epoch_{epoch - 2:02d}")
        if epoch > 2 and os.path.isdir(old_ep_dir):
            import shutil
            shutil.rmtree(old_ep_dir, ignore_errors=True)

    # 严格成对恢复同一最佳轮次的 projector_best + lora_best
    load_checkpoint(model, mode_save_dir, tag="best", device=device)

    # 在 Dev50 上按实测发射率校准阈值 tau，保证 C / D 与 A 的实际 token rate 严格对齐
    best_tau = calibrate_threshold_on_dev(
        model, dev_ds, prompt_ids, target_rate=args.target_rate, n_calib=50
    )

    dev50_best = evaluate_streaming(
        model, dev_ds, tokenizer, prompt_ids, max_eval_samples=50, emit_threshold=best_tau
    )
    preds_path = os.path.join(args.save_dir, f"preds_{args.mode}.jsonl")
    test_metrics = evaluate_streaming(
        model,
        test_ds,
        tokenizer,
        prompt_ids,
        max_eval_samples=args.max_eval_samples,
        emit_threshold=best_tau,
        save_preds_path=preds_path,
    )
    dev50_best["emit_threshold"] = best_tau
    test_metrics["emit_threshold"] = best_tau
    print(f"\n========== [BEST DEV50 ({args.mode})] ==========")
    print(json.dumps(dev50_best, indent=2, ensure_ascii=False))
    print(f"\n========== [FINAL TEST ({args.mode})] ==========")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))

    res_path = os.path.join(args.save_dir, f"results_{args.mode}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump({"dev50": dev50_best, "test": test_metrics}, f, indent=2, ensure_ascii=False)
    print(f"[Saved] Results written to {res_path}")


if __name__ == "__main__":
    main()
