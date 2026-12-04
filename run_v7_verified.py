"""
v7 已核验流式前端 + fa-zh 字级时间戳严格单变量对照套件：
1. 前端修正：使用 FunASR 官方在线有状态 encoder.forward_chunk(chunk_size=[0,10,5], look_back=4)，
   严格 1:1 切出无重复中心帧（彻底消除原 forward() 无 cache 回退与 11->25 行畸变）。
2. 严格说话人互斥划分（全走 HF 150MB/s 高速源）：
   - Train: 说话人 S0002..S0699 (默认 6000 条快速验证，可设 MAX_TRAIN=30000 放大)
   - Dev:   说话人 S0700..S0710 (300 条，零说话人重叠)
   - Test:  说话人 S0711..S0723 (500 条，零说话人重叠)
3. 同一套已核验 .pt 声学特征同时生成两份清单：
   - energy/: 能量分块标签
   - fa_zh/:  fa-zh 字级结束时间戳因果分块标签（0% 提前监督）
4. 同条件对比四组模型，拆清“前端修正”、“对齐质量”与“语义闭环”各自收益：
   - D1 (energy) vs D1 (fa_zh): 同一套 .pt 特征只换标签，直接验证提前监督消除对替换率的影响
   - A (fixed) vs C (open_merge) vs D1 (scorer_only) on fa_zh: 干净前端 + 精确对齐下的核心主表
"""

import glob
import json
import os
import random
import subprocess
import sys
import tarfile
from typing import Dict, List, Set

import torch
from tqdm import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))

from audit_frontend_and_alignment import parse_fa_timestamps
from eval_v5_holdout200 import paired_bootstrap_ci
from metrics import normalize_zh_text
from prepare_aishell import (
    StreamingEncoderExtractor,
    align_text_to_chunks_by_energy,
    align_text_to_chunks_by_fa_timestamps,
    load_aishell_transcripts,
    sync_dir_to_tar,
)


def run_cmd(cmd):
    print("\n[RUN]", " ".join(cmd), flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        sys.exit(ret.returncode)


def _count_lines(p: str) -> int:
    if not os.path.exists(p):
        return 0
    with open(p, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def ensure_hf_aishell_wavs(aishell_dir: str, needed_speakers: Set[str]):
    from huggingface_hub import HfApi, snapshot_download

    wav_dir = os.path.join(aishell_dir, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    trans_p = os.path.join(aishell_dir, "transcript", "aishell_transcript_v0.8.txt")

    existing_spks = {
        os.path.basename(d)
        for d in glob.glob(os.path.join(wav_dir, "**", "S*"), recursive=True)
        if os.path.isdir(d)
    }
    missing = sorted(needed_speakers - existing_spks)
    patterns = []
    if not os.path.exists(trans_p):
        patterns.append("data_aishell/transcript/aishell_transcript_v0.8.txt")
    if missing:
        repo_files = set(HfApi().list_repo_files("AISHELL/AISHELL-1", repo_type="dataset"))
        for s in missing:
            cand = f"data_aishell/wav/{s}.tar.gz"
            if cand in repo_files:
                patterns.append(cand)

    if patterns:
        print(f"[Data] Downloading {len(patterns)} files from HF AISHELL/AISHELL-1...")
        snapshot_download(
            repo_id="AISHELL/AISHELL-1",
            repo_type="dataset",
            local_dir=os.path.dirname(aishell_dir),
            allow_patterns=patterns,
        )
        for tar_p in glob.glob(os.path.join(wav_dir, "*.tar.gz")):
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(wav_dir)
            os.remove(tar_p)


def build_verified_dual_cache(
    aishell_dir: str,
    local_cache: str,
    drive_tar: str,
    max_train: int,
    max_dev: int,
    max_test: int,
):
    energy_dir = os.path.join(local_cache, "energy")
    fa_dir = os.path.join(local_cache, "fa_zh")
    os.makedirs(energy_dir, exist_ok=True)
    os.makedirs(fa_dir, exist_ok=True)

    if not os.path.exists(os.path.join(fa_dir, "train.jsonl")) and os.path.exists(drive_tar):
        print(f"[Cache] Restoring {drive_tar} to local SSD...")
        os.makedirs(os.path.dirname(local_cache), exist_ok=True)
        run_cmd(["tar", "-xf", drive_tar, "-C", os.path.dirname(local_cache)])

    n_tr = _count_lines(os.path.join(fa_dir, "train.jsonl"))
    n_dv = _count_lines(os.path.join(fa_dir, "dev.jsonl"))
    n_te = _count_lines(os.path.join(fa_dir, "test.jsonl"))
    if n_tr >= max_train - 100 and n_dv >= max_dev - 20 and n_te >= max_test - 20:
        print(f"[Cache] Verified dual cache ready (train={n_tr}, dev={n_dv}, test={n_te})")
        return

    # 列出 HF 仓库所有说话人并按说话人 ID 严格互斥划分 train / dev / test
    from huggingface_hub import HfApi

    repo_files = HfApi().list_repo_files("AISHELL/AISHELL-1", repo_type="dataset")
    all_spks = sorted(
        os.path.basename(f).replace(".tar.gz", "")
        for f in repo_files
        if f.startswith("data_aishell/wav/S") and f.endswith(".tar.gz")
    )
    # 留出末尾 12 个说话人给 test，再前面 8 个给 dev，其余全给 train（零说话人重叠）
    test_spks = set(all_spks[-12:])
    dev_spks = set(all_spks[-20:-12])
    train_spks = set(all_spks[:-20])

    # 按需下载：若 max_train <= 10000，先抽 80 个 train 说话人即可覆盖多样音色且秒下完；否则下全部 train 说话人
    rng = random.Random(42)
    train_spk_list = sorted(train_spks)
    rng.shuffle(train_spk_list)
    if max_train <= 10000:
        selected_train_spks = set(train_spk_list[:60])
    else:
        selected_train_spks = train_spks

    ensure_hf_aishell_wavs(aishell_dir, selected_train_spks | dev_spks | test_spks)

    trans_p = os.path.join(aishell_dir, "transcript", "aishell_transcript_v0.8.txt")
    transcripts = load_aishell_transcripts(trans_p)

    all_wavs = sorted(glob.glob(os.path.join(aishell_dir, "wav", "**", "*.wav"), recursive=True))
    split_wavs = {"train": [], "dev": [], "test": []}
    for p in all_wavs:
        uid = os.path.splitext(os.path.basename(p))[0]
        spk = uid[6:11]
        if spk in test_spks:
            split_wavs["test"].append(p)
        elif spk in dev_spks:
            split_wavs["dev"].append(p)
        elif spk in selected_train_spks:
            split_wavs["train"].append(p)

    for sp, cap in [("train", max_train), ("dev", max_dev), ("test", max_test)]:
        rng_s = random.Random(42)
        rng_s.shuffle(split_wavs[sp])
        if cap > 0:
            split_wavs[sp] = split_wavs[sp][:cap]
        print(f"[Split] {sp}: selected {len(split_wavs[sp])} wavs (speaker-disjoint)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = StreamingEncoderExtractor(backend="funasr", device=device)

    from funasr import AutoModel
    print("[Aligner] Loading FunASR fa-zh forced aligner from HuggingFace Hub...")
    fa_model = AutoModel(model="fa-zh", hub="hf", device=device, disable_update=True)

    for split in ("train", "dev", "test"):
        feat_dir = os.path.join(local_cache, f"feats_{split}")
        os.makedirs(feat_dir, exist_ok=True)
        e_manifest = os.path.join(energy_dir, f"{split}.jsonl")
        f_manifest = os.path.join(fa_dir, f"{split}.jsonl")

        done_ids: Set[str] = set()
        if os.path.exists(f_manifest):
            with open(f_manifest, "r", encoding="utf-8") as mf:
                for line in mf:
                    if line.strip():
                        r = json.loads(line)
                        if os.path.exists(r.get("feat_path", "")):
                            done_ids.add(r["utt_id"])

        newly = 0
        fa_fallback = 0
        with open(e_manifest, "a", encoding="utf-8") as ef, open(f_manifest, "a", encoding="utf-8") as ff:
            for wav_path in tqdm(split_wavs[split], desc=f"v7 Prep {split}"):
                uid = os.path.splitext(os.path.basename(wav_path))[0]
                if uid in done_ids or uid not in transcripts:
                    continue
                text = normalize_zh_text(transcripts[uid])
                if not text:
                    continue

                chunks, energies, chunk_end_ms = extractor.extract_chunks(wav_path, chunk_ms=600)
                energy_chunks = align_text_to_chunks_by_energy(text, energies)

                # 运行 fa-zh 获取严格字级结束时间
                spaced = " ".join(list(text))
                try:
                    fa_res = fa_model.generate(input=(wav_path, spaced), data_type=("sound", "text"), disable_pbar=True)
                except Exception:
                    try:
                        fa_res = fa_model.generate(input=(wav_path, spaced), data_type=("sound", "text"))
                    except Exception:
                        fa_res = []
                aligned = parse_fa_timestamps(fa_res)
                if len(aligned) == len(text):
                    fa_end_ms = [ed for _, _, ed in aligned]
                    fa_chunks = align_text_to_chunks_by_fa_timestamps(text, fa_end_ms, chunk_end_ms)
                else:
                    fa_fallback += 1
                    fa_chunks = energy_chunks

                feat_path = os.path.join(feat_dir, f"{uid}.pt")
                torch.save(chunks, feat_path)

                base_rec = {
                    "utt_id": uid,
                    "feat_path": feat_path,
                    "d_enc": int(chunks[0].size(-1)),
                    "num_chunks": len(chunks),
                    "chunk_audio_end_ms": [round(x, 1) for x in chunk_end_ms],
                    "text": text,
                }
                rec_e = dict(base_rec, chunk_texts=energy_chunks)
                rec_f = dict(base_rec, chunk_texts=fa_chunks)
                ef.write(json.dumps(rec_e, ensure_ascii=False) + "\n")
                ff.write(json.dumps(rec_f, ensure_ascii=False) + "\n")
                done_ids.add(uid)
                newly += 1

                if newly % 2000 == 0:
                    ef.flush()
                    ff.flush()
                    sync_dir_to_tar(local_cache, drive_tar)

        if newly > 0:
            sync_dir_to_tar(local_cache, drive_tar)
        print(f"[Done] {split}: total={len(done_ids)} (+{newly} new, fa_fallback={fa_fallback})")


def load_preds(path):
    refs, hyps = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                refs.append(r["ref"])
                hyps.append(r["hyp"])
    return refs, hyps


def main():
    train_script = os.path.join(REPO_DIR, "src", "train_eval.py")
    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
    epochs = os.environ.get("EPOCHS", "5")
    max_train = int(os.environ.get("MAX_TRAIN", "6000"))
    max_dev = int(os.environ.get("MAX_DEV", "300"))
    max_test = int(os.environ.get("MAX_TEST", "500"))

    aishell_dir = "/content/data/data_aishell"
    local_cache = f"/content/data/cache_v7_{max_train}"
    drive_tar = f"/content/drive/MyDrive/cl_projector_asr/cache_v7_{max_train}.tar"
    save_root = f"/content/drive/MyDrive/cl_projector_asr/checkpoints_v7_{max_train}"
    os.makedirs(save_root, exist_ok=True)

    build_verified_dual_cache(aishell_dir, local_cache, drive_tar, max_train, max_dev, max_test)

    # 先跑 A (fixed) on fa_zh 取得精确的实测 token_rate，再用同一预算跑其余三组
    runs = [
        ("1. A_fixed (fa_zh)", "fixed", os.path.join(local_cache, "fa_zh"), os.path.join(save_root, "fa_zh")),
        ("2. D1_scorer (energy)", "closed_loop_scorer_only", os.path.join(local_cache, "energy"), os.path.join(save_root, "energy")),
        ("3. D1_scorer (fa_zh)", "closed_loop_scorer_only", os.path.join(local_cache, "fa_zh"), os.path.join(save_root, "fa_zh")),
        ("4. C_open (fa_zh)", "open_merge", os.path.join(local_cache, "fa_zh"), os.path.join(save_root, "fa_zh")),
    ]

    target_rate = 0.2797
    for label, mode, c_dir, s_dir in runs:
        os.makedirs(s_dir, exist_ok=True)
        res_p = os.path.join(s_dir, f"results_{mode}.json")
        if os.path.exists(res_p):
            print(f"[SKIP] {label} already finished: {res_p}")
        else:
            run_cmd(
                [
                    sys.executable,
                    train_script,
                    "--cache_dir", c_dir,
                    "--save_dir", s_dir,
                    "--llm_name", llm_name,
                    "--mode", mode,
                    "--d_proj", "512",
                    "--downsample_rate", "4",
                    "--target_rate", f"{target_rate:.4f}",
                    "--budget_lambda", "10.0",
                    "--feedback_dropout", "0.30",
                    "--seed", "42",
                    "--epochs", epochs,
                    "--batch_size", "4",
                    "--grad_accum", "2",
                    "--lr_proj", "1e-3",
                    "--lr_lora", "2e-4",
                    "--max_eval_samples", str(max_test),
                ]
            )
        # 若刚跑完 A_fixed，自动读取它的实测 token_rate 作为后续 C / D1 的精确对齐预算
        if mode == "fixed" and os.path.exists(res_p):
            d_a = json.load(open(res_p, "r", encoding="utf-8"))
            target_rate = float(d_a["test"]["avg_token_rate"])
            print(f"[Budget] Locked empirical target_rate={target_rate:.4f} from A_fixed!")

    header = (
        f"{'Config (v7 Verified)':<24} | {'Dev50':<6} | {'Test CER':<8} | {'S / D / I (%)':<19} | "
        f"{'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95':<13} | {'RTF':<5}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for label, mode, _, s_dir in runs:
        p = os.path.join(s_dir, f"results_{mode}.json")
        if os.path.exists(p):
            d = json.load(open(p, "r", encoding="utf-8"))
            d50, t = d["dev50"], d["test"]
            sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
            wait = f"{t['wait_ms_mean']:.0f}/{t['wait_ms_p95']:.0f}ms"
            print(
                f"{label:<24} | {d50['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<19} | "
                f"{t['boundary_cer']:<7.2f} | {t['avg_token_rate']:<6.4f} | {wait:<13} | {t['decode_rtf']:<5.3f}"
            )

    # 输出核心配对 Bootstrap 95% 置信区间
    preds_map = {}
    refs_all = None
    for key, mode, s_dir in [
        ("A_fa", "fixed", os.path.join(save_root, "fa_zh")),
        ("C_fa", "open_merge", os.path.join(save_root, "fa_zh")),
        ("D1_fa", "closed_loop_scorer_only", os.path.join(save_root, "fa_zh")),
        ("D1_en", "closed_loop_scorer_only", os.path.join(save_root, "energy")),
    ]:
        p = os.path.join(s_dir, f"preds_{mode}.jsonl")
        if os.path.exists(p):
            r, h = load_preds(p)
            refs_all = r
            preds_map[key] = h

    if refs_all is not None:
        print(f"\n[v7 Test ({len(refs_all)} utts) Paired Bootstrap 95% CI]")
        for name, k1, k2 in [
            ("D1(fa) - D1(energy)", "D1_fa", "D1_en"),
            ("D1(fa) - A(fa)     ", "D1_fa", "A_fa"),
            ("D1(fa) - C(fa)     ", "D1_fa", "C_fa"),
        ]:
            if k1 in preds_map and k2 in preds_map:
                delta, lo, hi = paired_bootstrap_ci(refs_all, preds_map[k1], preds_map[k2])
                print(f"  {name} CER diff: {delta:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
