#!/usr/bin/env python3
"""
零训练诊断（Step 1）：在同一批 Dev300（cache_v8_30000/dev.jsonl）上直接对比：
  1. 原生 FunASR 流式 Paraformer (paraformer-zh-streaming, chunk_size=[0,10,5], 600ms 步进 + 300ms 右看)
  2. 现有 30k B_stateful_5x (4.87x 压缩, attn-only LoRA, 3 epoch 恒定 LR)

特点：
- 自动恢复 cache_v8_30000（若尚未解压）；
- 自动按需仅下载 Dev300 涉及的 ~8 个说话人 wav tar.gz（~250MB，数秒完成，无需重下 15GB OpenSLR）；
- 结果与逐句预测自动落盘到 Drive/checkpoints_v10_30k_tight/diag_dev300/，供 Step 2 增强版 B 直接三方配对对比。
"""
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from metrics import compute_streaming_metrics, levenshtein_align, normalize_zh_text
from run_v10_30k_tight import CACHE_DIR, CKPT_DIR, LLM_NAME, ensure_v8_cache, load_preds_map
from streaming_asr_model import StreamingSpeechLLM
from train_eval import (
    CachedChunkDataset,
    evaluate_streaming,
    get_precision_config,
    load_checkpoint,
    load_llm_with_lora,
)

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/content/data/data_aishell"))
DIAG_DIR = CKPT_DIR / "diag_dev300"


def speaker_from_utt_id(utt_id: str) -> str:
    # AISHELL-1 utt_id format: BAC009S0082W0121 -> S0082
    idx = utt_id.find("S")
    if idx != -1 and len(utt_id) >= idx + 5:
        return utt_id[idx : idx + 5]
    raise ValueError(f"Cannot parse AISHELL-1 speaker ID from utt_id={utt_id}")


def index_local_wavs(wav_root: Path) -> Dict[str, Path]:
    if not wav_root.exists():
        return {}
    return {p.stem: p for p in wav_root.rglob("*.wav")}


def ensure_dev300_wavs(utt_ids: List[str]) -> Dict[str, Path]:
    wav_root = DATA_ROOT / "wav"
    wav_map = index_local_wavs(wav_root)
    missing = [u for u in utt_ids if u not in wav_map]
    if not missing:
        print(f"[WAV] Found all {len(utt_ids)} Dev300 wavs locally under {wav_root}")
        return {u: wav_map[u] for u in utt_ids}

    missing_spks = sorted({speaker_from_utt_id(u) for u in missing})
    print(f"[WAV] Missing {len(missing)}/{len(utt_ids)} wavs across {len(missing_spks)} speakers: {missing_spks}")
    print("[WAV] Downloading ONLY these speaker tarballs from HuggingFace AISHELL/AISHELL-1...")

    from huggingface_hub import snapshot_download

    patterns = [f"data_aishell/wav/{spk}.tar.gz" for spk in missing_spks]
    snapshot_download(
        repo_id="AISHELL/AISHELL-1",
        repo_type="dataset",
        local_dir=str(DATA_ROOT.parent),
        allow_patterns=patterns,
    )

    wav_root.mkdir(parents=True, exist_ok=True)
    for spk in missing_spks:
        tgz = wav_root / f"{spk}.tar.gz"
        if not tgz.exists():
            raise FileNotFoundError(
                f"Speaker tarball {tgz} not found after HF download! "
                f"If speaker {spk} is outside HF S0002..S0101, please ensure OpenSLR 33 is extracted under {DATA_ROOT}."
            )
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(wav_root)

    wav_map = index_local_wavs(wav_root)
    still_missing = [u for u in utt_ids if u not in wav_map]
    assert not still_missing, f"Still missing {len(still_missing)} wavs after extraction: {still_missing[:5]}"
    print(f"[WAV] Ready! Resolved all {len(utt_ids)} Dev300 wavs.")
    return {u: wav_map[u] for u in utt_ids}


def eval_native_paraformer_dev300(dev_records: List[Dict], wav_map: Dict[str, Path]) -> Dict:
    pred_path = DIAG_DIR / "preds_paraformer_dev300.jsonl"
    res_path = DIAG_DIR / "metrics_paraformer_dev300.json"
    expected_ids = {r["utt_id"] for r in dev_records}

    if pred_path.exists() and res_path.exists():
        pm = load_preds_map(pred_path)
        if set(pm.keys()) == expected_ids:
            print(f"[Skip] Found verified Native Paraformer Dev300 predictions: {pred_path}")
            return json.loads(res_path.read_text(encoding="utf-8"))

    from funasr import AutoModel
    import torchaudio

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Paraformer] Loading native paraformer-zh-streaming on {device} (chunk_size=[0,10,5])...")
    model = AutoModel(
        model="paraformer-zh-streaming",
        hub="hf",
        device=device,
        disable_update=True,
    )

    chunk_size = [0, 10, 5]  # 600ms step, 300ms right lookahead (exact match to feature extractor)
    encoder_chunk_look_back = 4
    decoder_chunk_look_back = 1
    chunk_stride = chunk_size[1] * 960  # 9600 samples = 600ms @ 16kHz

    pred_records: List[Dict] = []
    ref_chunks_list: List[List[str]] = []
    hyp_texts: List[str] = []
    total_audio_sec = 0.0

    t0 = time.time()
    for rec in tqdm(dev_records, desc="Native Paraformer [0,10,5] Dev300"):
        uid = rec["utt_id"]
        wav, sr = sf.read(str(wav_map[uid]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
            sr = 16000
        total_audio_sec += len(wav) / 16000.0

        cache = {}
        total_chunks = max(1, int((len(wav) - 1) / chunk_stride + 1))
        pieces: List[str] = []
        for ci in range(total_chunks):
            chunk = wav[ci * chunk_stride : (ci + 1) * chunk_stride]
            is_final = ci == total_chunks - 1
            res = model.generate(
                input=chunk,
                cache=cache,
                is_final=is_final,
                chunk_size=chunk_size,
                encoder_chunk_look_back=encoder_chunk_look_back,
                decoder_chunk_look_back=decoder_chunk_look_back,
                disable_pbar=True,
            )
            if res and isinstance(res, list) and res[0].get("text"):
                pieces.append(str(res[0]["text"]))

        raw_hyp = "".join(pieces)
        hyp = normalize_zh_text(raw_hyp)
        ref_chunks_list.append(rec["chunk_texts"])
        hyp_texts.append(hyp)
        pred_records.append(
            {
                "utt_id": uid,
                "ref": rec["text"],
                "hyp": hyp,
                "raw_hyp": raw_hyp,
                "chunk_texts": rec["chunk_texts"],
            }
        )

    elapsed = time.time() - t0
    m = compute_streaming_metrics(ref_chunks_list, hyp_texts)
    m["decode_rtf"] = round(elapsed / max(total_audio_sec, 1e-6), 3)
    m["eval_samples"] = len(dev_records)
    m["eval_sec_per_utt"] = round(elapsed / max(len(dev_records), 1), 3)

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    with open(pred_path, "w", encoding="utf-8") as f:
        for pr in pred_records:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    res_path.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] Native Paraformer Dev300 -> {res_path}")
    return m


def eval_existing_b_dev300(dev_records: List[Dict]) -> Dict:
    pred_path = DIAG_DIR / "preds_b_stateful_dev300.jsonl"
    res_path = DIAG_DIR / "metrics_b_stateful_dev300.json"
    expected_ids = {r["utt_id"] for r in dev_records}

    if pred_path.exists() and res_path.exists():
        pm = load_preds_map(pred_path)
        if set(pm.keys()) == expected_ids:
            print(f"[Skip] Found verified existing B_stateful_5x Dev300 predictions: {pred_path}")
            return json.loads(res_path.read_text(encoding="utf-8"))

    b_dir = CKPT_DIR / "stateful_fixed_merge"
    assert (b_dir / "projector_best.pt").exists(), f"Missing existing B checkpoint: {b_dir}/projector_best.pt"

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
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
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
    print(f"[Saved] Existing B_stateful_5x Dev300 -> {res_path}")
    return m


def paired_bootstrap_ci(
    preds_a: Dict[str, Dict], preds_b: Dict[str, Dict], utt_ids: List[str], n_boot: int = 2000, seed: int = 42
):
    pairs = []
    for uid in utt_ids:
        ref = normalize_zh_text(preds_a[uid]["ref"])
        ha = normalize_zh_text(preds_a[uid]["hyp"])
        hb = normalize_zh_text(preds_b[uid]["hyp"])
        sa, da, ia, _ = levenshtein_align(list(ref), list(ha))
        sb, db, ib, _ = levenshtein_align(list(ref), list(hb))
        pairs.append((sa + da + ia, sb + db + ib, len(ref)))
    n = len(pairs)
    tot_a = sum(x[0] for x in pairs)
    tot_b = sum(x[1] for x in pairs)
    tot_r = sum(x[2] for x in pairs)
    obs = 100.0 * (tot_a - tot_b) / max(tot_r, 1)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        ea = eb = er = 0
        for _ in range(n):
            a, b, r = pairs[rng.randrange(n)]
            ea += a
            eb += b
            er += r
        diffs.append(100.0 * (ea - eb) / max(er, 1))
    diffs.sort()
    return obs, diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)], tot_a - tot_b, tot_r


def main():
    ensure_v8_cache()
    dev_jsonl = CACHE_DIR / "dev.jsonl"
    dev_records = [
        json.loads(l) for l in dev_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    utt_ids = [r["utt_id"] for r in dev_records]
    print(f"[Diag] Loaded {len(dev_records)} utterances from {dev_jsonl}")

    wav_map = ensure_dev300_wavs(utt_ids)
    m_pf = eval_native_paraformer_dev300(dev_records, wav_map)
    m_b = eval_existing_b_dev300(dev_records)

    pf_preds = load_preds_map(DIAG_DIR / "preds_paraformer_dev300.jsonl")
    b_preds = load_preds_map(DIAG_DIR / "preds_b_stateful_dev300.jsonl")

    print("\n" + "=" * 100)
    print(f"Dev300 Zero-Training Diagnosis (N={len(utt_ids)}, RefChars={m_pf['total_ref_chars']})")
    print("=" * 100)
    print(f"{'System':<36} | {'CER%':>6} | {'S/D/I (%)':>14} | {'S/D/I (cnt)':>14} | {'Bnd%':>6} | {'RTF':>5}")
    print("-" * 100)
    for name, m in [
        ("1. Native Paraformer [0,10,5]", m_pf),
        ("2. Existing B_stateful_5x (30k)", m_b),
    ]:
        sdi_p = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        print(
            f"{name:<36} | {m['cer']:>6.2f} | {sdi_p:>14} | {sdi_c:>14} | "
            f"{m['boundary_cer']:>6.2f} | {m['decode_rtf']:>5.3f}"
        )

    diff, lo, hi, dc, tr = paired_bootstrap_ci(b_preds, pf_preds, utt_ids)
    print("\n[Paired Bootstrap 95% CI on Dev300]")
    print(f"  B_stateful_5x - Native Paraformer: diff={diff:+.3f} pp ({dc:+d} / {tr} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")

    print("\n[Sample Comparisons (First 5 utterances where B != Paraformer)]")
    shown = 0
    for uid in utt_ids:
        ref = normalize_zh_text(pf_preds[uid]["ref"])
        h_pf = normalize_zh_text(pf_preds[uid]["hyp"])
        h_b = normalize_zh_text(b_preds[uid]["hyp"])
        if h_pf != h_b:
            print(f"  {uid}")
            print(f"    REF : {ref}")
            print(f"    PF  : {h_pf}")
            print(f"    B5x : {h_b}")
            shown += 1
            if shown >= 5:
                break


if __name__ == "__main__":
    main()
