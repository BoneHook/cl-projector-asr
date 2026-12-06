#!/usr/bin/env python3
"""
v8 30,000 条规模严格单变量扩量实验套件（A_fixed / C_v3 / D1_v3）：
1. 固定 v7 已核验 [0,10,5] 真流式前端 + fa-zh 精确对齐 + v3 零扣帧保序合并实现；
2. 严格说话人互斥划分（并固化 split_v8_30000.json）：
   - Train: 30,000 条（前 105 个说话人，与 Dev/Test 严格互斥）
   - Dev:   300 条（[-32:-24] 共 8 个说话人）
   - Test:  1,000 条 = 500 条全新未见过说话人 (Test-Fresh: [-24:-12]) + 500 条 v7 同源测试说话人 (Test-v7-Overlap: [-12:])
3. Cosine 学习率退火做成开关（LR_SCHEDULE=constant 默认关闭），本轮严格控制单变量（仅扩数据量）；
4. 零泄露预算锁定：仅用 A_fixed 在 Dev50 上的实测 avg_token_rate 锁定预算，冻结阈值后评测 1,000 句；
5. 自动断点续传（每 2,000 条特征原子备份 Drive tar；训练按 epoch 断点续传）；
6. 复用已验证的配对 Bootstrap 95% 置信区间（严格按 utt_id 核齐全部样本），主比较预先定为 D1_v3 - C_v3，
   并单列 Test-1000 (All) / Test-Fresh (全新 500 句) / Test-v7-Overlap (500 句) 的完整 S/D/I、边界 CER 与实测 token 率！
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))

from audit_frontend_and_alignment import parse_fa_timestamps
from metrics import compute_streaming_metrics, levenshtein_align, normalize_zh_text
from prepare_aishell import (
    StreamingEncoderExtractor,
    align_text_to_chunks_by_energy,
    align_text_to_chunks_by_fa_timestamps,
    load_aishell_transcripts,
    sync_dir_to_tar,
)

# ================= 可通过环境变量覆盖的超参 =================
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/content/data/data_aishell"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", "/content/data/cache_v8_30000"))
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/cl_projector_asr"))
SYNC_TAR = DRIVE_ROOT / "cache_v8_30000.tar"
CKPT_DIR = DRIVE_ROOT / "checkpoints_v8_30000"
SPLIT_JSON = DRIVE_ROOT / "split_v8_30000.json"

MAX_TRAIN = int(os.environ.get("MAX_TRAIN", "30000"))
MAX_DEV = int(os.environ.get("MAX_DEV", "300"))
MAX_TEST_FRESH = int(os.environ.get("MAX_TEST_FRESH", "500"))
MAX_TEST_OVERLAP = int(os.environ.get("MAX_TEST_OVERLAP", "500"))
MAX_TEST = MAX_TEST_FRESH + MAX_TEST_OVERLAP

LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
EPOCHS = int(os.environ.get("EPOCHS", "4"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
LR_SCHEDULE = os.environ.get("LR_SCHEDULE", "constant")  # 默认关闭 cosine，可设 LR_SCHEDULE=cosine 开启
SYNC_EVERY = int(os.environ.get("SYNC_EVERY", "2000"))
SEED = 42


def download_hf_aishell_30k() -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    从 HF 高速源按说话人严格互斥切分下载所需 tar 包：
    - overlap_test_spks: 末尾 12 个说话人 [-12:]（与 v7 Test500 同源）
    - dev_spks:          [-20:-12] 共 8 个说话人（与 v7 Dev300 同源）
    - fresh_test_spks:   扣除 v7 train(60) / v7 dev(8) / v7 test(12) 后完全未接触过的 12 个说话人
    - train_spks:        剩余说话人中取前 need_train_spks 个（与 Dev / Fresh-Test / Overlap-Test 严格互斥）
    """
    from huggingface_hub import HfApi, snapshot_download

    all_files = HfApi().list_repo_files("AISHELL/AISHELL-1", repo_type="dataset")
    spk_files = sorted(f for f in all_files if f.startswith("data_aishell/wav/S") and f.endswith(".tar.gz"))
    assert len(spk_files) >= 140, f"HF AISHELL-1 说话人包不足: {len(spk_files)}"

    to_spk = lambda f: Path(f).name.replace(".tar.gz", "")
    overlap_test_files = spk_files[-12:]        # v7 Test500 同源 12 个说话人
    dev_files = spk_files[-20:-12]              # v7 Dev300 同源 8 个说话人

    # 精确复现 v7_6000 所选的 60 个训练说话人，确保 Test-Fresh 与整个 v7 (train+dev+test) 零重叠！
    v7_train_pool = sorted(to_spk(f) for f in spk_files[:-20])
    rng_v7 = random.Random(42)
    rng_v7.shuffle(v7_train_pool)
    v7_train_spks = set(v7_train_pool[:60])

    untouched_files = [f for f in spk_files[:-20] if to_spk(f) not in v7_train_spks]
    fresh_test_files = untouched_files[-12:]    # 整个研究过程中从未见过的 12 个说话人
    fresh_test_set = set(fresh_test_files)

    train_pool = [f for f in spk_files[:-20] if f not in fresh_test_set]
    need_train_spks = min(len(train_pool), max(105, int(MAX_TRAIN / 300) + 10))
    train_files = train_pool[:need_train_spks]

    # 严格断言零重叠
    assert not ({to_spk(f) for f in fresh_test_files} & (v7_train_spks | {to_spk(f) for f in dev_files} | {to_spk(f) for f in overlap_test_files}))

    selected_files = ["data_aishell/transcript/aishell_transcript_v0.8.txt"] + train_files + dev_files + fresh_test_files + overlap_test_files
    wav_dir = DATA_ROOT / "wav"
    existing_spks = {p.name for p in wav_dir.iterdir() if p.is_dir()} if wav_dir.exists() else set()
    needed_spks = {Path(f).name.replace(".tar.gz", "") for f in selected_files if f.endswith(".tar.gz")}
    missing_spks = needed_spks - existing_spks

    if missing_spks or not (DATA_ROOT / "transcript" / "aishell_transcript_v0.8.txt").exists():
        dl_list = ["data_aishell/transcript/aishell_transcript_v0.8.txt"] + [
            f for f in selected_files if f.endswith(".tar.gz") and Path(f).name.replace(".tar.gz", "") in missing_spks
        ]
        print(f"[Data] Downloading {len(dl_list)} files from HF AISHELL/AISHELL-1...")
        snapshot_download(
            repo_id="AISHELL/AISHELL-1",
            repo_type="dataset",
            local_dir=str(DATA_ROOT.parent),
            allow_patterns=dl_list,
        )
        for gz in sorted(wav_dir.glob("*.tar.gz")):
            spk = gz.name.replace(".tar.gz", "")
            if not (wav_dir / spk).exists():
                with tarfile.open(gz, "r:gz") as tf:
                    tf.extractall(wav_dir)
            gz.unlink(missing_ok=True)
    else:
        print(f"[Data] All {len(needed_spks)} speaker directories already extracted.")

    to_spks = lambda flist: [Path(f).name.replace(".tar.gz", "") for f in flist]
    return to_spks(train_files), to_spks(dev_files), to_spks(fresh_test_files), to_spks(overlap_test_files)


def collect_wavs_for_speakers(speakers: List[str], transcripts: Dict[str, str], max_n: int, seed: int) -> List[Path]:
    wav_dir = DATA_ROOT / "wav"
    wavs: List[Path] = []
    for spk in speakers:
        spk_dir = wav_dir / spk
        if spk_dir.exists():
            for p in sorted(spk_dir.rglob("*.wav")):
                if p.stem in transcripts:
                    wavs.append(p)
    rng = random.Random(seed)
    rng.shuffle(wavs)
    return wavs[:max_n]


def build_or_load_split(transcripts: Dict[str, str]) -> Dict[str, List[str]]:
    """固化并加载严格说话人互斥的 train / dev / test_fresh / test_overlap 名单"""
    if SPLIT_JSON.exists():
        data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
        print(
            f"[Split] Loaded frozen split from {SPLIT_JSON}: "
            f"train={len(data['train'])}, dev={len(data['dev'])}, "
            f"test_fresh={len(data['test_fresh'])}, test_overlap={len(data['test_overlap'])}"
        )
        return data

    train_spks, dev_spks, fresh_spks, overlap_spks = download_hf_aishell_30k()
    assert not (set(train_spks) & set(dev_spks))
    assert not (set(train_spks) & set(fresh_spks))
    assert not (set(train_spks) & set(overlap_spks))
    assert not (set(dev_spks) & set(fresh_spks))
    assert not (set(dev_spks) & set(overlap_spks))
    assert not (set(fresh_spks) & set(overlap_spks))

    train_wavs = collect_wavs_for_speakers(train_spks, transcripts, MAX_TRAIN, seed=SEED)
    dev_wavs = collect_wavs_for_speakers(dev_spks, transcripts, MAX_DEV, seed=SEED + 1)
    fresh_wavs = collect_wavs_for_speakers(fresh_spks, transcripts, MAX_TEST_FRESH, seed=SEED + 2)
    overlap_wavs = collect_wavs_for_speakers(overlap_spks, transcripts, MAX_TEST_OVERLAP, seed=SEED + 3)

    split_data = {
        "train_spks": train_spks,
        "dev_spks": dev_spks,
        "test_fresh_spks": fresh_spks,
        "test_overlap_spks": overlap_spks,
        "train": [str(p) for p in train_wavs],
        "dev": [str(p) for p in dev_wavs],
        "test_fresh": [str(p) for p in fresh_wavs],
        "test_overlap": [str(p) for p in overlap_wavs],
        "test_fresh_ids": [p.stem for p in fresh_wavs],
        "test_overlap_ids": [p.stem for p in overlap_wavs],
    }
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    SPLIT_JSON.write_text(json.dumps(split_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Split] Created and froze {SPLIT_JSON}: "
        f"train={len(train_wavs)}, dev={len(dev_wavs)}, "
        f"test_fresh={len(fresh_wavs)}, test_overlap={len(overlap_wavs)}"
    )
    return split_data


def restore_cache_from_drive():
    if not (CACHE_DIR / "train.jsonl").exists() and SYNC_TAR.exists():
        print(f"[Resume] Restoring {CACHE_DIR} from {SYNC_TAR}...")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(SYNC_TAR, "r") as tf:
            tf.extractall(CACHE_DIR)
        print("[Resume] Cache restored successfully!")


def prepare_fa_cache(split_data: Dict[str, List[str]], transcripts: Dict[str, str]):
    """提取已核验 [0,10,5] 真流式特征 + fa-zh 精确对齐标签（支持每 2,000 条原子备份与断点续传）"""
    restore_cache_from_drive()

    feats_dir = CACHE_DIR / "feats"
    feats_dir.mkdir(parents=True, exist_ok=True)

    # 严格验收缓存完整度：dev/test 必须 100% 匹配冻结名单，train 允许 <= 0.5% 坏音跳过
    expected = {
        "train": (len(split_data["train"]), int(len(split_data["train"]) * 0.995)),
        "dev": (len(split_data["dev"]), len(split_data["dev"])),
        "test": (len(split_data["test_fresh"]) + len(split_data["test_overlap"]), len(split_data["test_fresh"]) + len(split_data["test_overlap"])),
    }
    all_ready = True
    for sp, (_, min_n) in expected.items():
        mf = CACHE_DIR / f"{sp}.jsonl"
        if not mf.exists() or sum(1 for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()) < min_n:
            all_ready = False
            break
    if all_ready:
        print(f"[Cache] All v8 30k manifests already ready in {CACHE_DIR}, skipping extraction!")
        return

    # 确保所有需要的音频文件已在本地
    download_hf_aishell_30k()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = StreamingEncoderExtractor(backend="funasr", device=device)

    from funasr import AutoModel
    print("[Aligner] Loading FunASR fa-zh forced aligner from HuggingFace Hub...")
    fa_model = AutoModel(model="fa-zh", hub="hf", device=device, disable_update=True)

    splits_wavs = {
        "train": [Path(p) for p in split_data["train"]],
        "dev": [Path(p) for p in split_data["dev"]],
        "test": [Path(p) for p in split_data["test_fresh"]] + [Path(p) for p in split_data["test_overlap"]],
    }

    for sp_name, wavs in splits_wavs.items():
        mf = CACHE_DIR / f"{sp_name}.jsonl"
        existing_ids = set()
        if mf.exists():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if os.path.exists(r.get("feat_path", "")):
                        existing_ids.add(r["utt_id"])

        new_cnt = 0
        fa_fallback = 0
        with open(mf, "a", encoding="utf-8") as fout:
            for wav_path in tqdm(wavs, desc=f"v8 Prep {sp_name}"):
                utt_id = wav_path.stem
                if utt_id in existing_ids:
                    continue
                raw_text = transcripts.get(utt_id, "")
                text = normalize_zh_text(raw_text)
                if not text:
                    continue

                pt_path = feats_dir / f"{utt_id}.pt"
                try:
                    chunk_feats, chunk_energies, chunk_end_ms = extractor.extract_chunks(str(wav_path), chunk_ms=600)
                except Exception as e:
                    print(f"[Warn] Skip {utt_id}: {e}")
                    continue

                if len(chunk_feats) == 0:
                    continue

                spaced = " ".join(list(text))
                try:
                    fa_res = fa_model.generate(input=(str(wav_path), spaced), data_type=("sound", "text"), disable_pbar=True)
                except Exception:
                    try:
                        fa_res = fa_model.generate(input=(str(wav_path), spaced), data_type=("sound", "text"))
                    except Exception:
                        fa_res = []
                aligned = parse_fa_timestamps(fa_res)
                if len(aligned) == len(text):
                    fa_end_ms = [ed for _, _, ed in aligned]
                    fa_chunks = align_text_to_chunks_by_fa_timestamps(text, fa_end_ms, chunk_end_ms)
                else:
                    fa_chunks = align_text_to_chunks_by_energy(text, chunk_energies)
                    fa_fallback += 1

                torch.save(chunk_feats, str(pt_path))
                rec = {
                    "utt_id": utt_id,
                    "feat_path": str(pt_path),
                    "d_enc": int(chunk_feats[0].size(-1)),
                    "num_chunks": len(chunk_feats),
                    "chunk_audio_end_ms": [round(x, 1) for x in chunk_end_ms],
                    "text": text,
                    "chunk_texts": fa_chunks,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing_ids.add(utt_id)
                new_cnt += 1

                if SYNC_EVERY > 0 and new_cnt % SYNC_EVERY == 0:
                    fout.flush()
                    sync_dir_to_tar(str(CACHE_DIR), str(SYNC_TAR))

        if new_cnt > 0:
            sync_dir_to_tar(str(CACHE_DIR), str(SYNC_TAR))
        print(f"[Done] {sp_name}: total={len(existing_ids)} (+{new_cnt} new, fa_fallback={fa_fallback})")

    del extractor, fa_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_train(mode: str, target_rate: float) -> Tuple[Dict, float]:
    res_file = CKPT_DIR / f"results_{mode}.json"
    time_file = CKPT_DIR / f"timing_{mode}.json"
    if res_file.exists():
        print(f"[Skip] Already completed: {res_file}")
        res = json.loads(res_file.read_text(encoding="utf-8"))
        elapsed = json.loads(time_file.read_text(encoding="utf-8"))["elapsed_sec"] if time_file.exists() else 0.0
        return res, elapsed

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_DIR / "src" / "train_eval.py"),
        "--cache_dir", str(CACHE_DIR),
        "--save_dir", str(CKPT_DIR),
        "--llm_name", LLM_NAME,
        "--mode", mode,
        "--d_proj", "512",
        "--downsample_rate", "4",
        "--target_rate", f"{target_rate:.4f}",
        "--budget_lambda", "10.0",
        "--feedback_dropout", "0.30",
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH_SIZE),
        "--grad_accum", str(GRAD_ACCUM),
        "--lr_proj", "1e-3",
        "--lr_lora", "2e-4",
        "--lr_schedule", LR_SCHEDULE,
        "--max_eval_samples", str(MAX_TEST),
    ]
    print("\n[RUN]", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    elapsed = time.time() - t0
    time_file.write_text(json.dumps({"mode": mode, "elapsed_sec": round(elapsed, 1), "elapsed_hr": round(elapsed / 3600.0, 2)}, indent=2), encoding="utf-8")
    return json.loads(res_file.read_text(encoding="utf-8")), elapsed


def load_preds_map(pred_path: Path) -> Dict[str, Dict]:
    return {
        r["utt_id"]: r
        for r in (json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }


def paired_bootstrap_by_ids(
    rows_a: Dict[str, Dict],
    rows_b: Dict[str, Dict],
    utt_ids: List[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float, int, int]:
    """复用 eval_v5_holdout200.py 的逐句配对 Bootstrap，严格核齐全部 utt_id"""
    for u in utt_ids:
        assert u in rows_a and u in rows_b, f"Missing utt_id {u} in predictions!"

    pairs = []
    tot_ea = tot_eb = tot_n = 0
    for u in utt_ids:
        ref_n = normalize_zh_text(rows_a[u]["ref"])
        assert ref_n == normalize_zh_text(rows_b[u]["ref"]), f"Ref mismatch on {u}!"
        if not ref_n:
            continue
        ea, _ = levenshtein_align(ref_n, normalize_zh_text(rows_a[u]["hyp"]))
        eb, _ = levenshtein_align(ref_n, normalize_zh_text(rows_b[u]["hyp"]))
        pairs.append((len(ref_n), ea - eb))
        tot_ea += ea
        tot_eb += eb
        tot_n += len(ref_n)

    delta_pp = 100.0 * (tot_ea - tot_eb) / max(tot_n, 1)
    rng = random.Random(seed)
    ests = []
    k = len(pairs)
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=k)
        ests.append(100.0 * sum(d for _, d in sample) / max(sum(n for n, _ in sample), 1))
    ests.sort()
    return delta_pp, ests[int(0.025 * n_boot) - 1], ests[int(0.975 * n_boot) - 1], (tot_ea - tot_eb), tot_n


def eval_slice_summary(slice_name: str, utt_ids: List[str], preds_by_mode: Dict[str, Dict[str, Dict]]):
    print("\n" + "=" * 124)
    print(f"SLICE: {slice_name} (N={len(utt_ids)} utts)")
    print(f"{'Config':<22} | {'CER%':<6} | {'S/D/I (%)':<17} | {'S/D/I (cnt)':<16} | {'Match':<6} | {'Bnd%':<6} | {'NonB%':<6} | {'Rate':<6} | {'Wait(ms)':<10}")
    print("-" * 124)

    for label, mode in [
        ("A_fixed", "fixed"),
        ("C_v3 (open_merge)", "open_merge"),
        ("D1_v3 (scorer_only)", "closed_loop_scorer_only"),
    ]:
        rmap = preds_by_mode[mode]
        ref_chunks_list = [rmap[u]["chunk_texts"] for u in utt_ids]
        hyp_texts = [rmap[u]["hyp"] for u in utt_ids]
        m = compute_streaming_metrics(ref_chunks_list, hyp_texts)
        matched = m["total_ref_chars"] - m["sub_cnt"] - m["del_cnt"]

        all_w = []
        rates = []
        for u in utt_ids:
            all_w.extend(rmap[u].get("wait_steps", []))
            rates.append(float(rmap[u].get("token_rate", 0.0)))
        mean_rate = sum(rates) / max(len(rates), 1)
        if all_w:
            sw = sorted(all_w)
            w_mean = sum(sw) / len(sw) * 120.0
            w_p95 = sw[min(len(sw) - 1, int(0.95 * len(sw)))] * 120.0
            w_str = f"{w_mean:.0f}/{w_p95:.0f}"
        else:
            w_str = "N/A"

        sdi_r = f"{m['sub_rate']:.1f}/{m['del_rate']:.1f}/{m['ins_rate']:.1f}"
        sdi_c = f"{m['sub_cnt']}/{m['del_cnt']}/{m['ins_cnt']}"
        print(
            f"{label:<22} | {m['cer']:<6.2f} | {sdi_r:<17} | {sdi_c:<16} | "
            f"{matched:<6} | {m['boundary_cer']:<6.2f} | {m['non_boundary_cer']:<6.2f} | "
            f"{mean_rate:<6.4f} | {w_str:<10}"
        )

    print(f"\n[Paired Bootstrap 95% CI on {slice_name} (Primary: D1_v3 - C_v3)]")
    for cmp_name, ma, mb in [
        ("PRIMARY: D1_v3 - C_v3", "closed_loop_scorer_only", "open_merge"),
        ("D1_v3 - A_fixed",       "closed_loop_scorer_only", "fixed"),
        ("C_v3  - A_fixed",       "open_merge",              "fixed"),
    ]:
        delta, lo, hi, ediff, tot_n = paired_bootstrap_by_ids(preds_by_mode[ma], preds_by_mode[mb], utt_ids)
        print(f"  {cmp_name:<24} diff={delta:+.3f} pp ({ediff:+d} / {tot_n} chars)  95% CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    print(f"[Config] v8 Scale: train={MAX_TRAIN}, dev={MAX_DEV}, test={MAX_TEST} (fresh={MAX_TEST_FRESH} + overlap={MAX_TEST_OVERLAP}), epochs={EPOCHS}, lr_schedule={LR_SCHEDULE}")
    transcript_path = DATA_ROOT / "transcript" / "aishell_transcript_v0.8.txt"
    if not transcript_path.exists():
        download_hf_aishell_30k()
    transcripts = load_aishell_transcripts(str(transcript_path))

    split_data = build_or_load_split(transcripts)
    prepare_fa_cache(split_data, transcripts)

    # 1. 先跑 A_fixed，并用 Dev50 实测 avg_token_rate 锁定预算（零测试集泄露！）
    res_a, t_a = run_train("fixed", target_rate=0.3047)
    dev_locked_rate = float(res_a["dev50"]["avg_token_rate"])
    print(f"\n[Budget] Locked empirical target_rate={dev_locked_rate:.4f} from A_fixed DEV50 (zero test leakage!)")

    # 2. 跑 C_v3 (open_merge)
    res_c, t_c = run_train("open_merge", target_rate=dev_locked_rate)

    # 3. 跑 D1_v3 (closed_loop_scorer_only)
    res_d1, t_d1 = run_train("closed_loop_scorer_only", target_rate=dev_locked_rate)

    # 汇总官方结果 + GPU 耗时
    print("\n" + "=" * 124)
    print(f"{'Overall Run Summary (Test1000)':<28} | {'Dev50':<6} | {'Test CER':<8} | {'S/D/I (%)':<17} | {'Rate (Dev/Test)':<15} | {'RTF':<5} | {'GPU Hr':<6}")
    print("-" * 124)
    for name, r, sec in [
        ("1. A_fixed", res_a, t_a),
        ("2. C_v3 (open_merge)", res_c, t_c),
        ("3. D1_v3 (scorer_only)", res_d1, t_d1),
    ]:
        t = r["test"]
        d = r["dev50"]
        sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
        rates = f"{d['avg_token_rate']:.4f}/{t['avg_token_rate']:.4f}"
        print(f"{name:<28} | {d['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<17} | {rates:<15} | {t['decode_rtf']:<5.3f} | {sec/3600.0:<6.2f}")

    # 分层统计（All 1000 / Fresh 500 / v7-Overlap 500），严格与冻结名单核齐全部 utt_id
    preds_by_mode = {
        "fixed": load_preds_map(CKPT_DIR / "preds_fixed.jsonl"),
        "open_merge": load_preds_map(CKPT_DIR / "preds_open_merge.jsonl"),
        "closed_loop_scorer_only": load_preds_map(CKPT_DIR / "preds_closed_loop_scorer_only.jsonl"),
    }
    fresh_set = set(split_data["test_fresh_ids"])
    overlap_set = set(split_data["test_overlap_ids"])
    frozen_all_set = fresh_set | overlap_set

    for m_name, pmap in preds_by_mode.items():
        missing = frozen_all_set - set(pmap.keys())
        extra = set(pmap.keys()) - frozen_all_set
        assert not missing and not extra, f"[{m_name}] Frozen test roster mismatch! missing={len(missing)}, extra={len(extra)}"

    common_all = sorted(frozen_all_set)
    fresh_ids = sorted(fresh_set)
    overlap_ids = sorted(overlap_set)
    print(
        f"\n[Roster Verified] Frozen test match: All={len(common_all)}/{len(frozen_all_set)} | "
        f"Fresh={len(fresh_ids)}/{len(fresh_set)} | Overlap={len(overlap_ids)}/{len(overlap_set)}"
    )

    eval_slice_summary("Test-1000 (All)", common_all, preds_by_mode)
    if fresh_ids:
        eval_slice_summary("Test-Fresh (Brand-New Never-Seen Speakers)", fresh_ids, preds_by_mode)
    if overlap_ids:
        eval_slice_summary("Test-v7-Overlap (Same Speakers as v7)", overlap_ids, preds_by_mode)


if __name__ == "__main__":
    main()
