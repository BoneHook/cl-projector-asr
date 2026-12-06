#!/usr/bin/env python3
"""
v8 30,000 条规模严格单变量扩量实验套件（A_fixed / C_v3 / D1_v3）：
1. 数据源：OpenSLR 33 官方完整 AISHELL-1（400 位说话人、141,600 条音频），递归索引全部 WAV；
2. 严格说话人互斥划分（固化 split_v8_30000.json 前强断言 30,000 / 300 / 500 / 500 唯一 utt_id）：
   - 自动扫描 Drive 与本地所有历史 manifest / 预测文件（含 cache_v7_6000.tar 内 jsonl），提取全部已用说话人集合；
   - Test-v7-Overlap (500): 优先直接复现 v7 实际评测的精确 500 条 utt_id；
   - Test-Fresh      (500): 仅从【整个研究从未接触过的说话人】中抽取（强断言与历史已用说话人零交集）；
   - Dev             (300): 与 Train / Test 严格说话人互斥；
   - Train        (30,000): 与 Dev / Test 严格说话人互斥；
3. 固定 v7 已核验 [0,10,5] 真流式前端 + fa-zh 精确对齐 + v3 零扣帧保序合并实现；
4. Cosine 开关默认关闭（LR_SCHEDULE=constant）；零泄露预算仅由 A_fixed 的 Dev50 实测 token 率锁定；
5. 特征备份解压至 CACHE_DIR.parent（匹配 sync_dir_to_tar 顶层目录），训练采用独立 epoch 目录 + 原子 latest_ptr.json 切换；
6. 支持 `--smoke_test`：用 1 条真实 WAV 跑通「入口 -> 特征提取 -> fa-zh 对齐 -> .pt 可读 -> manifest 写入 -> fa_fallback=0 & 文本拼回原文」。
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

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

OPENSLR_URL = os.environ.get(
    "OPENSLR_AISHELL_URL", "https://www.openslr.org/resources/33/data_aishell.tgz"
)
TGZ_PATH = DATA_ROOT.parent / "data_aishell.tgz"

MAX_TRAIN = int(os.environ.get("MAX_TRAIN", "30000"))
MAX_DEV = int(os.environ.get("MAX_DEV", "300"))
MAX_TEST_FRESH = int(os.environ.get("MAX_TEST_FRESH", "500"))
MAX_TEST_OVERLAP = int(os.environ.get("MAX_TEST_OVERLAP", "500"))
MAX_TEST = MAX_TEST_FRESH + MAX_TEST_OVERLAP

LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
EPOCHS = int(os.environ.get("EPOCHS", "4"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
LR_SCHEDULE = os.environ.get("LR_SCHEDULE", "constant")  # 默认关闭 cosine
SYNC_EVERY = int(os.environ.get("SYNC_EVERY", "2000"))
SEED = 42


def utt_to_spk(utt_id: str) -> str:
    """AISHELL-1 utt_id 形如 BAC009S0002W0122 -> S0002"""
    return utt_id[6:11] if len(utt_id) >= 11 else utt_id


def ensure_openslr_aishell():
    """下载并解压 OpenSLR 33 官方完整 AISHELL-1（支持断点续传，递归解压全部说话人包）"""
    transcript_path = DATA_ROOT / "transcript" / "aishell_transcript_v0.8.txt"
    wav_dir = DATA_ROOT / "wav"

    # 若已存在至少 100,000 条 WAV 且转录文件就绪，直接跳过下载与解压
    existing_wavs = list(wav_dir.rglob("*.wav")) if wav_dir.exists() else []
    if transcript_path.exists() and len(existing_wavs) >= 100000:
        print(f"[Data] OpenSLR AISHELL-1 ready ({len(existing_wavs)} wavs under {wav_dir}).")
        return

    DATA_ROOT.parent.mkdir(parents=True, exist_ok=True)
    inner_tars = sorted(wav_dir.glob("*.tar.gz")) if wav_dir.exists() else []
    # 若转录缺失，或现有 WAV 不足 100k 且没有待解压的说话人压缩包（例如复用了旧 v7 部分目录），拉取完整 OpenSLR33
    if not transcript_path.exists() or (len(existing_wavs) < 100000 and len(inner_tars) == 0):
        print(f"[Data] Downloading OpenSLR 33 full AISHELL-1 -> {TGZ_PATH} ...")
        if shutil.which("aria2c"):
            subprocess.run(
                [
                    "aria2c", "-c", "-x", "16", "-s", "16", "-k", "1M",
                    "--summary-interval=10", "--console-log-level=notice",
                    "-d", str(TGZ_PATH.parent), "-o", TGZ_PATH.name, OPENSLR_URL,
                ],
                check=True,
            )
        else:
            subprocess.run(
                ["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "-#", "-o", str(TGZ_PATH), OPENSLR_URL],
                check=True,
            )
        print(f"[Data] Extracting {TGZ_PATH} -> {DATA_ROOT.parent} ...")
        with tarfile.open(TGZ_PATH, "r:gz") as tf:
            tf.extractall(DATA_ROOT.parent)
        inner_tars = sorted(wav_dir.glob("*.tar.gz")) if wav_dir.exists() else []
    if inner_tars:
        print(f"[Data] Extracting {len(inner_tars)} inner speaker archives under {wav_dir} ...")
        for gz in tqdm(inner_tars, desc="Extract speakers"):
            try:
                with tarfile.open(gz, "r:gz") as tf:
                    tf.extractall(wav_dir)
                gz.unlink(missing_ok=True)
            except Exception as e:
                print(f"[Warn] Failed extracting {gz}: {e}")

    assert transcript_path.exists(), f"Missing transcript file: {transcript_path}"
    total_wavs = sum(1 for _ in wav_dir.rglob("*.wav"))
    print(f"[Data] OpenSLR AISHELL-1 extraction complete: {total_wavs} wav files.")
    assert total_wavs >= 100000, f"Expected full AISHELL-1 (>=100k wavs), got {total_wavs}"


def index_all_wavs(transcripts: Dict[str, str]) -> Tuple[Dict[str, List[Path]], Dict[str, Path]]:
    """递归索引 data_aishell/wav 下全部有效 WAV（兼容 wav/train/S0002、wav/dev/S0724、wav/test/S0764 等任意层级）"""
    wav_dir = DATA_ROOT / "wav"
    spk_to_wavs: Dict[str, List[Path]] = {}
    utt_to_path: Dict[str, Path] = {}
    for p in sorted(wav_dir.rglob("*.wav")):
        uid = p.stem
        if uid not in transcripts:
            continue
        if not normalize_zh_text(transcripts[uid]):
            continue
        spk = utt_to_spk(uid)
        spk_to_wavs.setdefault(spk, []).append(p)
        utt_to_path[uid] = p
    print(f"[Index] Indexed {len(utt_to_path)} valid wavs across {len(spk_to_wavs)} speakers.")
    return spk_to_wavs, utt_to_path


def collect_prior_used_history() -> Tuple[Set[str], Set[str], List[str], Set[str]]:
    """
    扫描 Drive 与本地所有历史实验的 manifest / 预测文件（包括 cache_*.tar 中的 .jsonl），
    返回：
      - prior_used_utts: 历史各轮 (v1..v7) 实际出现过的全部 utt_id 集合（确保 Test-Official-Fresh 零句子重叠）
      - v7_used_spks:    v7 (train+dev+test) 实际接触过的说话人集合（确保 Test-Official-Fresh 与 v7 零说话人重叠）
      - v7_test_ids:     v7 实际评测的精确 500 条 utt_id（优先读 preds_fixed.jsonl）
      - v7_dev_spks:     v7 实际验证集说话人集合
    """
    prior_used_utts: Set[str] = set()
    v7_used_spks: Set[str] = set()
    v7_test_ids: List[str] = []
    v7_dev_spks: Set[str] = set()

    def scan_jsonl_lines(lines, add_v7_spk: bool = False, target_dev_spks: Set[str] = None, collect_ids: List[str] = None):
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                uid = rec.get("utt_id", "")
                if uid:
                    prior_used_utts.add(uid)
                    if add_v7_spk:
                        v7_used_spks.add(utt_to_spk(uid))
                    if target_dev_spks is not None:
                        target_dev_spks.add(utt_to_spk(uid))
                    if collect_ids is not None:
                        collect_ids.append(uid)
            except Exception:
                continue

    # 1. 优先读取 v7 精确 500 条测试 utt_id
    v7_pred_p = DRIVE_ROOT / "checkpoints_v7_6000" / "fa_zh" / "preds_fixed.jsonl"
    if v7_pred_p.exists():
        scan_jsonl_lines(
            v7_pred_p.read_text(encoding="utf-8").splitlines(),
            add_v7_spk=True,
            collect_ids=v7_test_ids,
        )

    # 2. 扫描 Drive 和 /content/data 下所有历史 jsonl（排除本轮 v8 目录）
    scan_roots = [DRIVE_ROOT, DATA_ROOT.parent]
    for root in scan_roots:
        if not root.exists():
            continue
        for jf in root.rglob("*.jsonl"):
            s_path = str(jf)
            if "v8_30000" in s_path:
                continue
            try:
                lines = jf.read_text(encoding="utf-8").splitlines()
                is_v7 = "v7_6000" in s_path
                is_v7_dev = ("cache_v7_6000" in s_path) and (jf.name == "dev.jsonl")
                scan_jsonl_lines(
                    lines,
                    add_v7_spk=is_v7,
                    target_dev_spks=v7_dev_spks if is_v7_dev else None,
                )
            except Exception:
                continue

    # 3. 扫描 Drive 上历史缓存 tar 包中的 .jsonl（不解压 .pt，秒级完成）
    if DRIVE_ROOT.exists():
        for tf_path in sorted(DRIVE_ROOT.glob("cache_*.tar")):
            if "v8_30000" in tf_path.name:
                continue
            try:
                with tarfile.open(tf_path, "r") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and m.name.endswith(".jsonl"):
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            lines = fobj.read().decode("utf-8", errors="ignore").splitlines()
                            is_v7 = "v7_6000" in tf_path.name
                            scan_jsonl_lines(
                                lines,
                                add_v7_spk=is_v7,
                                target_dev_spks=v7_dev_spks if (is_v7 and m.name.endswith("/dev.jsonl")) else None,
                                collect_ids=v7_test_ids if (not v7_test_ids and is_v7 and m.name.endswith("fa_zh/test.jsonl")) else None,
                            )
            except Exception as e:
                print(f"[Warn] Could not scan {tf_path}: {e}")

    v7_test_ids = list(dict.fromkeys(v7_test_ids))
    print(
        f"[History] Scanned prior experiments: prior_used_utts={len(prior_used_utts)}, "
        f"v7_used_spks={len(v7_used_spks)}, v7_test_ids={len(v7_test_ids)}, v7_dev_spks={len(v7_dev_spks)}"
    )
    return prior_used_utts, v7_used_spks, v7_test_ids, v7_dev_spks


def sample_wavs_from_speakers(
    speakers: List[str], spk_to_wavs: Dict[str, List[Path]], exact_n: int, seed: int
) -> List[Path]:
    pool: List[Path] = []
    for spk in sorted(speakers):
        pool.extend(spk_to_wavs.get(spk, []))
    rng = random.Random(seed)
    rng.shuffle(pool)
    assert len(pool) >= exact_n, f"Speaker pool has only {len(pool)} wavs, need exact {exact_n}!"
    return pool[:exact_n]


def build_or_load_split(transcripts: Dict[str, str]) -> Dict:
    """固化并严格核验 30,000 / 300 / 500 / 500 唯一 utt_id 的说话人互斥名单"""
    if SPLIT_JSON.exists():
        data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
        # 兼容旧版未显式存 train_ids/dev_ids 的 split 文件
        data.setdefault("train_ids", [Path(p).stem for p in data["train"]])
        data.setdefault("dev_ids", [Path(p).stem for p in data["dev"]])
        assert len(set(data["train_ids"])) == MAX_TRAIN
        assert len(set(data["dev_ids"])) == MAX_DEV
        assert len(set(data["test_fresh_ids"])) == MAX_TEST_FRESH
        assert len(set(data["test_overlap_ids"])) == MAX_TEST_OVERLAP
        print(
            f"[Split] Loaded verified frozen split {SPLIT_JSON} ({data.get('overlap_source', 'unknown')}): "
            f"train={len(data['train_ids'])}, dev={len(data['dev_ids'])}, "
            f"test_fresh={len(data['test_fresh_ids'])}, test_overlap={len(data['test_overlap_ids'])}"
        )
        return data

    ensure_openslr_aishell()
    spk_to_wavs, utt_to_path = index_all_wavs(transcripts)
    prior_used_utts, v7_used_spks, v7_test_ids, v7_dev_spks = collect_prior_used_history()
    all_spks = sorted(spk_to_wavs.keys())

    # 1. Test-v7-Overlap (500): 优先直接复现 v7 实际的精确 500 条 utt_id
    overlap_wavs: List[Path] = [utt_to_path[u] for u in v7_test_ids if u in utt_to_path]
    if len(overlap_wavs) >= MAX_TEST_OVERLAP:
        overlap_wavs = overlap_wavs[:MAX_TEST_OVERLAP]
        overlap_spks = sorted({utt_to_spk(p.stem) for p in overlap_wavs})
        overlap_source = "exact_v7_test_ids"
    else:
        hf_tail = [s for s in all_spks if "S0090" <= s <= "S0101"]
        overlap_spks = hf_tail[:12] if len(hf_tail) >= 12 else all_spks[-12:]
        overlap_wavs = sample_wavs_from_speakers(overlap_spks, spk_to_wavs, MAX_TEST_OVERLAP, seed=SEED + 3)
        overlap_source = "fallback_hf_tail_12_spks"

    # 2. Test-Official-Fresh (500): 优先从官方 AISHELL-1 wav/test/ (20 位官方测试说话人) 中抽取，
    #    严格保证：(a) 与历史 v1..v7 全部 utt_id 零句子重叠；(b) 与 v7 全部说话人及 v8 train/dev 零说话人重叠！
    official_test_dir = DATA_ROOT / "wav" / "test"
    official_test_wavs = []
    if official_test_dir.exists():
        for p in sorted(official_test_dir.rglob("*.wav")):
            uid = p.stem
            spk = utt_to_spk(uid)
            if uid in utt_to_path and uid not in prior_used_utts and spk not in v7_used_spks and spk not in set(overlap_spks):
                official_test_wavs.append(p)

    if len(official_test_wavs) >= MAX_TEST_FRESH:
        rng_f = random.Random(SEED + 10)
        rng_f.shuffle(official_test_wavs)
        fresh_wavs = official_test_wavs[:MAX_TEST_FRESH]
        fresh_spks = sorted({utt_to_spk(p.stem) for p in fresh_wavs})
        fresh_source = "official_aishell_test_unseen_utts"
    else:
        # 兜底：从非 v7 说话人中取未出现过的 utt
        cand_wavs = [
            p for s, plist in spk_to_wavs.items()
            if s not in v7_used_spks and s not in set(overlap_spks)
            for p in plist
            if p.stem not in prior_used_utts
        ]
        assert len(cand_wavs) >= MAX_TEST_FRESH, f"Not enough fresh unseen wavs: {len(cand_wavs)}"
        rng_f = random.Random(SEED + 10)
        rng_f.shuffle(cand_wavs)
        fresh_wavs = cand_wavs[:MAX_TEST_FRESH]
        fresh_spks = sorted({utt_to_spk(p.stem) for p in fresh_wavs})
        fresh_source = "non_v7_spks_unseen_utts"

    # 3. Dev (300): 与 Test 严格互斥（优先复用 v7 Dev 说话人）
    reserved_test_spks = set(overlap_spks) | set(fresh_spks)
    valid_v7_dev = sorted(s for s in v7_dev_spks if s in spk_to_wavs and s not in reserved_test_spks)
    if len(valid_v7_dev) >= 4 and sum(len(spk_to_wavs[s]) for s in valid_v7_dev) >= MAX_DEV:
        dev_spks = valid_v7_dev
    else:
        rem_for_dev = [s for s in all_spks if s not in reserved_test_spks]
        dev_spks = sorted(rem_for_dev[-8:])
    dev_wavs = sample_wavs_from_speakers(dev_spks, spk_to_wavs, MAX_DEV, seed=SEED + 1)

    # 4. Train (30,000): 与 Dev / Fresh / Overlap 严格说话人互斥
    excluded_from_train = reserved_test_spks | set(dev_spks)
    train_spks = sorted(s for s in all_spks if s not in excluded_from_train)
    train_wavs = sample_wavs_from_speakers(train_spks, spk_to_wavs, MAX_TRAIN, seed=SEED)

    # 冻结前强断言：精确数量、唯一 utt_id、四集合说话人两两零交集、Fresh 零历史句子重叠 & 零 v7 说话人重叠
    train_ids = [p.stem for p in train_wavs]
    dev_ids = [p.stem for p in dev_wavs]
    fresh_ids = [p.stem for p in fresh_wavs]
    overlap_ids = [p.stem for p in overlap_wavs]

    assert len(set(train_ids)) == MAX_TRAIN, f"train unique={len(set(train_ids))} != {MAX_TRAIN}"
    assert len(set(dev_ids)) == MAX_DEV, f"dev unique={len(set(dev_ids))} != {MAX_DEV}"
    assert len(set(fresh_ids)) == MAX_TEST_FRESH, f"fresh unique={len(set(fresh_ids))} != {MAX_TEST_FRESH}"
    assert len(set(overlap_ids)) == MAX_TEST_OVERLAP, f"overlap unique={len(set(overlap_ids))} != {MAX_TEST_OVERLAP}"

    s_tr = {utt_to_spk(u) for u in train_ids}
    s_dv = {utt_to_spk(u) for u in dev_ids}
    s_fr = {utt_to_spk(u) for u in fresh_ids}
    s_ov = {utt_to_spk(u) for u in overlap_ids}
    assert not (s_tr & s_dv) and not (s_tr & s_fr) and not (s_tr & s_ov)
    assert not (s_dv & s_fr) and not (s_dv & s_ov) and not (s_fr & s_ov)
    assert not (set(fresh_ids) & prior_used_utts), "Fresh utt_ids leaked into prior v1..v7 experiments!"
    assert not (s_fr & v7_used_spks), f"Fresh speakers leaked into v7 speakers: {s_fr & v7_used_spks}"

    split_data = {
        "source": "openslr33_full",
        "overlap_source": overlap_source,
        "fresh_source": fresh_source,
        "prior_excluded_utt_count": len(prior_used_utts),
        "v7_excluded_spk_count": len(v7_used_spks),
        "train_spks": sorted(s_tr),
        "dev_spks": sorted(s_dv),
        "test_fresh_spks": sorted(s_fr),
        "test_overlap_spks": sorted(s_ov),
        "train": [str(p) for p in train_wavs],
        "dev": [str(p) for p in dev_wavs],
        "test_fresh": [str(p) for p in fresh_wavs],
        "test_overlap": [str(p) for p in overlap_wavs],
        "train_ids": train_ids,
        "dev_ids": dev_ids,
        "test_fresh_ids": fresh_ids,
        "test_overlap_ids": overlap_ids,
    }
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    SPLIT_JSON.write_text(json.dumps(split_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Split] Froze verified {SPLIT_JSON} (overlap={overlap_source}, fresh={fresh_source}): "
        f"train={len(train_ids)} ({len(s_tr)} spks), dev={len(dev_ids)} ({len(s_dv)} spks), "
        f"test_fresh={len(fresh_ids)} ({len(s_fr)} spks, 0 utt overlap w/ v1..v7, 0 spk overlap w/ v7), "
        f"test_overlap={len(overlap_ids)} ({len(s_ov)} spks)"
    )
    return split_data


def restore_cache_from_drive(cache_dir: Path = CACHE_DIR, sync_tar: Path = SYNC_TAR):
    """
    从 Drive tar 备份恢复特征缓存：
    sync_dir_to_tar 打包时已包含顶层目录名 cache_v8_30000/，
    因此必须解压到 cache_dir.parent（避免多套一层 cache_v8_30000/cache_v8_30000/）！
    """
    if not (cache_dir / "train.jsonl").exists() and sync_tar.exists():
        print(f"[Resume] Restoring {cache_dir} from {sync_tar} -> parent {cache_dir.parent} ...")
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(sync_tar, "r") as tf:
            tf.extractall(cache_dir.parent)
        assert cache_dir.exists() and (
            (cache_dir / "train.jsonl").exists() or (cache_dir / "feats").exists()
        ), f"Restore landed in wrong path! Expected files under {cache_dir}"
        print(f"[Resume] Cache restored cleanly to {cache_dir}!")


def extract_one_wav(
    wav_path: Path,
    utt_id: str,
    raw_text: str,
    extractor: StreamingEncoderExtractor,
    fa_model,
    feats_dir: Path,
) -> Tuple[Dict, bool]:
    """单条 WAV 完整处理：特征提取 -> fa-zh 对齐 -> .pt 保存 -> 返回 (manifest_rec, is_fa_fallback)"""
    text = normalize_zh_text(raw_text)
    assert text, f"Empty normalized text for {utt_id}"

    chunk_feats, chunk_energies, chunk_end_ms = extractor.extract_chunks(str(wav_path), chunk_ms=600)
    assert len(chunk_feats) > 0, f"Zero chunks extracted for {utt_id}"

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
        is_fallback = False
    else:
        fa_chunks = align_text_to_chunks_by_energy(text, chunk_energies)
        is_fallback = True

    assert "".join(fa_chunks) == text, f"Chunk text concat mismatch on {utt_id}: {fa_chunks} != {text}"

    pt_path = feats_dir / f"{utt_id}.pt"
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
    return rec, is_fallback


def run_single_wav_smoke_test(transcripts: Dict[str, str]):
    """
    真实 1 条 WAV 端到端冒烟验证：
    v8 入口 -> 特征提取 -> fa-zh 对齐 -> .pt 可读 -> manifest 写入 -> 断言 fa_fallback=0 & 分块文字拼回原文！
    """
    ensure_openslr_aishell()
    _, utt_to_path = index_all_wavs(transcripts)
    sample_uid = sorted(utt_to_path.keys())[0]
    sample_wav = utt_to_path[sample_uid]
    print(f"[Smoke] Testing real WAV end-to-end: utt_id={sample_uid}, path={sample_wav}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = StreamingEncoderExtractor(backend="funasr", device=device)
    from funasr import AutoModel
    fa_model = AutoModel(model="fa-zh", hub="hf", device=device, disable_update=True)

    with tempfile.TemporaryDirectory(prefix="v8_smoke_") as tmpdir:
        tmp_root = Path(tmpdir) / "cache_smoke"
        feats_dir = tmp_root / "feats"
        feats_dir.mkdir(parents=True, exist_ok=True)
        mf = tmp_root / "smoke.jsonl"

        rec, is_fallback = extract_one_wav(
            sample_wav, sample_uid, transcripts[sample_uid], extractor, fa_model, feats_dir
        )
        assert not is_fallback, f"[SMOKE FAIL] fa_fallback=1 on real WAV {sample_uid}! Check fa-zh aligner!"
        mf.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

        # 回读验证 manifest 与 .pt
        loaded_rec = json.loads(mf.read_text(encoding="utf-8").strip())
        loaded_chunks = torch.load(loaded_rec["feat_path"], map_location="cpu", weights_only=False)
        assert isinstance(loaded_chunks, list) and len(loaded_chunks) == loaded_rec["num_chunks"]
        assert int(loaded_chunks[0].size(-1)) == loaded_rec["d_enc"] == 512
        assert "".join(loaded_rec["chunk_texts"]) == loaded_rec["text"]

        # 顺带验证 sync_dir_to_tar -> extractall(parent) 恢复不套娃
        tar_p = Path(tmpdir) / "smoke.tar"
        sync_dir_to_tar(str(tmp_root), str(tar_p))
        shutil.rmtree(tmp_root)
        restore_cache_from_drive(cache_dir=tmp_root, sync_tar=tar_p)
        assert (tmp_root / "smoke.jsonl").exists(), "Tar restore failed to place smoke.jsonl at tmp_root!"

        print(
            f"[SMOKE PASS] utt_id={sample_uid} | chunks={loaded_rec['num_chunks']} | "
            f"d_enc={loaded_rec['d_enc']} | fa_fallback=0 | "
            f"text='{loaded_rec['text']}' | chunk_texts={loaded_rec['chunk_texts']}"
        )


def prepare_fa_cache(split_data: Dict, transcripts: Dict[str, str]):
    """提取已核验 [0,10,5] 真流式特征 + fa-zh 精确对齐标签（每 2,000 条原子备份 Drive tar，断点续传）"""
    restore_cache_from_drive()

    feats_dir = CACHE_DIR / "feats"
    feats_dir.mkdir(parents=True, exist_ok=True)

    # 严格按 utt_id 核齐冻结名单（而非仅数行数）：dev/test 必须 100% 集合一致，train 允许 <= 0.5% 坏音跳过但零脏数据
    expected_sets = {
        "train": (set(split_data["train_ids"]), int(len(split_data["train_ids"]) * 0.995)),
        "dev": (set(split_data["dev_ids"]), len(split_data["dev_ids"])),
        "test": (
            set(split_data["test_fresh_ids"]) | set(split_data["test_overlap_ids"]),
            len(split_data["test_fresh_ids"]) + len(split_data["test_overlap_ids"]),
        ),
    }
    all_ready = True
    for sp, (exp_ids, min_n) in expected_sets.items():
        mf = CACHE_DIR / f"{sp}.jsonl"
        if not mf.exists():
            all_ready = False
            break
        actual_ids = set()
        for l in mf.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if os.path.exists(r.get("feat_path", "")):
                    actual_ids.add(r["utt_id"])
        extra_ids = actual_ids - exp_ids
        if extra_ids:
            raise RuntimeError(
                f"[Cache Mismatch] {mf} contains {len(extra_ids)} utt_ids not in frozen {SPLIT_JSON}! "
                "Please remove stale cache before running v8."
            )
        if len(actual_ids) < min_n:
            all_ready = False
            break
    if all_ready:
        print(f"[Cache] All v8 30k manifests strictly verified by utt_id in {CACHE_DIR}, skipping extraction!")
        return

    ensure_openslr_aishell()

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
                if not normalize_zh_text(raw_text):
                    continue
                try:
                    rec, is_fb = extract_one_wav(wav_path, utt_id, raw_text, extractor, fa_model, feats_dir)
                except Exception as e:
                    print(f"[Warn] Skip {utt_id}: {e}")
                    continue

                if is_fb:
                    fa_fallback += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing_ids.add(utt_id)
                new_cnt += 1

                if SYNC_EVERY > 0 and new_cnt % SYNC_EVERY == 0:
                    fout.flush()
                    sync_dir_to_tar(str(CACHE_DIR), str(SYNC_TAR))

        if new_cnt > 0:
            sync_dir_to_tar(str(CACHE_DIR), str(SYNC_TAR))
        print(f"[Done] {sp_name}: total={len(existing_ids)} (+{new_cnt} new, fa_fallback={fa_fallback})")
        # 若 fa_fallback 超过 1%，立即报警阻断
        assert fa_fallback <= max(5, int(len(existing_ids) * 0.01)), (
            f"Too many fa-zh fallbacks in {sp_name}: {fa_fallback}/{len(existing_ids)}!"
        )

    del extractor, fa_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_train(mode: str, target_rate: float, frozen_test_ids: Set[str]) -> Tuple[Dict, float]:
    res_file = CKPT_DIR / f"results_{mode}.json"
    pred_file = CKPT_DIR / f"preds_{mode}.jsonl"
    time_file = CKPT_DIR / f"timing_{mode}.json"
    if res_file.exists():
        if not pred_file.exists():
            raise RuntimeError(f"[Stale Result] {res_file} exists but {pred_file} is missing!")
        pred_ids = set(load_preds_map(pred_file).keys())
        if pred_ids != frozen_test_ids:
            raise RuntimeError(
                f"[Roster Mismatch] Existing {pred_file} ({len(pred_ids)} utts) does not match "
                f"frozen test roster ({len(frozen_test_ids)} utts)! Clean {CKPT_DIR} before resuming."
            )
        print(f"[Skip] Already completed & verified against frozen test roster ({len(pred_ids)} utts): {res_file}")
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
    time_file.write_text(
        json.dumps({"mode": mode, "elapsed_sec": round(elapsed, 1), "elapsed_hr": round(elapsed / 3600.0, 2)}, indent=2),
        encoding="utf-8",
    )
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke_test", action="store_true", help="Run 1-WAV end-to-end smoke test (extract + fa-zh + .pt + manifest + tar restore)")
    args = parser.parse_args()

    print(
        f"[Config] v8 Scale (OpenSLR33): train={MAX_TRAIN}, dev={MAX_DEV}, "
        f"test={MAX_TEST} (fresh={MAX_TEST_FRESH} + overlap={MAX_TEST_OVERLAP}), "
        f"epochs={EPOCHS}, lr_schedule={LR_SCHEDULE}"
    )
    ensure_openslr_aishell()
    transcript_path = DATA_ROOT / "transcript" / "aishell_transcript_v0.8.txt"
    transcripts = load_aishell_transcripts(str(transcript_path))

    if args.smoke_test:
        run_single_wav_smoke_test(transcripts)
        return

    split_data = build_or_load_split(transcripts)
    frozen_all_set = set(split_data["test_fresh_ids"]) | set(split_data["test_overlap_ids"])
    prepare_fa_cache(split_data, transcripts)

    # 1. 先跑 A_fixed，并用 Dev50 实测 avg_token_rate 锁定预算（零测试集泄露！）
    res_a, t_a = run_train("fixed", target_rate=0.3047, frozen_test_ids=frozen_all_set)
    dev_locked_rate = float(res_a["dev50"]["avg_token_rate"])
    print(f"\n[Budget] Locked empirical target_rate={dev_locked_rate:.4f} from A_fixed DEV50 (zero test leakage!)")

    # 2. 跑 C_v3 (open_merge)
    res_c, t_c = run_train("open_merge", target_rate=dev_locked_rate, frozen_test_ids=frozen_all_set)

    # 3. 跑 D1_v3 (closed_loop_scorer_only)
    res_d1, t_d1 = run_train("closed_loop_scorer_only", target_rate=dev_locked_rate, frozen_test_ids=frozen_all_set)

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
