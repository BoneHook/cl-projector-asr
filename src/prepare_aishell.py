import argparse
import glob
import json
import math
import os
import random
import subprocess
from typing import Dict, List, Set, Tuple

import torch


def load_aishell_transcripts(transcript_path: str) -> Dict[str, str]:
    trans: Dict[str, str] = {}
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                utt_id = parts[0]
                text = "".join(parts[1:])
                trans[utt_id] = text
    return trans


def align_text_to_chunks_by_energy(
    text: str,
    chunk_energies: List[float],
) -> List[str]:
    """
    基于每个 chunk 的声学能量占比（过滤静音段），将参考文本自然分配到各个语音块中。
    特点：
    - 全静音块自动分配空字符串 ""，用于训练模型在静音块发射 0 token 并跳过 LLM；
    - 相比按时间均匀切分，能大幅贴合实际发声区间；
    - 后续也可无缝替换为 CTC forced alignment 时间戳。
    """
    num_chunks = len(chunk_energies)
    if num_chunks == 0:
        return []
    if len(text) == 0:
        return [""] * num_chunks

    max_e = max(chunk_energies) if len(chunk_energies) > 0 else 1.0
    # 能量低于峰值 8% 的块视为静音/背景底噪块
    active_weights = [e if e >= 0.08 * max_e else 0.0 for e in chunk_energies]
    total_w = sum(active_weights)
    if total_w <= 1e-8:
        active_weights = [1.0] * num_chunks
        total_w = float(num_chunks)

    n_chars = len(text)
    chunk_texts: List[str] = [""] * num_chunks
    active_indices = [i for i, w in enumerate(active_weights) if w > 0.0]
    last_active_idx = active_indices[-1]

    cursor = 0
    cum_w = 0.0
    for idx in active_indices:
        if idx == last_active_idx:
            chunk_texts[idx] = text[cursor:]
            cursor = n_chars
        else:
            cum_w += active_weights[idx]
            target_end = int(round(n_chars * (cum_w / total_w)))
            target_end = max(cursor, min(n_chars, target_end))
            chunk_texts[idx] = text[cursor:target_end]
            cursor = target_end

    assert "".join(chunk_texts) == text, f"Alignment invariant violated: {chunk_texts} vs {text}"
    return chunk_texts


class StreamingEncoderExtractor:
    """
    封装流式语音编码器特征提取：
    - backend='funasr': 使用 FunASR 原生中文流式 Paraformer Encoder（推荐，学术界认可度高）
    - backend='fbank': 极速 80 维 Mel-Fbank（本地调试或无网络测试备用）
    """

    def __init__(self, backend: str = "funasr", device: str = "cuda"):
        self.backend = backend
        self.device = device
        self.d_enc = 80

        if backend == "funasr":
            from funasr import AutoModel

            print("[Extractor] Loading FunASR streaming Paraformer encoder from HuggingFace Hub (fast CDN)...")
            self.model = AutoModel(
                model="paraformer-zh-streaming",
                hub="hf",
                device=device,
                disable_update=True,
            )
            self.inner_model = self.model.model
            self.inner_model.eval()
            self.frontend = self.model.kwargs["frontend"]
            self.d_enc = 512
        else:
            self.d_enc = 80

    @torch.no_grad()
    def extract_chunks(
        self,
        wav_path: str,
        chunk_ms: int = 640,
    ) -> Tuple[List[torch.Tensor], List[float]]:
        import soundfile as sf
        import torchaudio
        wav, sr = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        wav_t = torch.from_numpy(wav)
        if sr != 16000:
            wav_t = torchaudio.functional.resample(wav_t, sr, 16000)
            sr = 16000

        chunk_samples = int(sr * chunk_ms / 1000)
        num_chunks = max(1, math.ceil(wav_t.numel() / chunk_samples))

        if self.backend == "funasr":
            # FunASR WavFrontendOnline 的内部 cache 在 CPU 上，因此先在 CPU 提取 Fbank，再送 GPU 跑流式 Encoder
            speech_cpu = wav_t.unsqueeze(0).cpu()
            speech_lengths_cpu = torch.tensor([wav_t.numel()], dtype=torch.long)
            try:
                feats, feats_lengths = self.frontend(
                    speech_cpu, speech_lengths_cpu, cache={}, is_final=True
                )
            except TypeError:
                feats, feats_lengths = self.frontend(speech_cpu, speech_lengths_cpu)

            feats = feats.to(self.device)
            feats_lengths = feats_lengths.to(self.device)
            # Paraformer frontend 经过 LFR (6x下采样 -> 60ms/帧)
            total_frames = int(feats_lengths[0].item())
            frames_per_chunk = max(1, int(round(chunk_ms / 60.0)))

            cache = {}
            chunk_feats: List[torch.Tensor] = []
            chunk_energies: List[float] = []

            for start in range(0, total_frames, frames_per_chunk):
                end = min(total_frames, start + frames_per_chunk)
                sub_f = feats[:, start:end, :]
                sub_len = torch.tensor([end - start], dtype=torch.long, device=self.device)
                is_final = (end >= total_frames)

                try:
                    # FunASR Streaming Paraformer Encoder 原生流式接口
                    enc_res = self.inner_model.encoder(
                        sub_f,
                        sub_len,
                        cache=cache,
                        is_final=is_final,
                    )
                except TypeError:
                    # 兼容不同 FunASR 版本签名
                    enc_res = self.inner_model.encoder(sub_f, sub_len)

                enc_out = enc_res[0] if isinstance(enc_res, (tuple, list)) else enc_res
                chunk_feats.append(enc_out.squeeze(0).half().cpu())  # [L_c, 512]
                # 用对应波形段 RMS 作为能量估计
                s_wav = int(start * 0.06 * sr)
                e_wav = min(wav_t.numel(), int(end * 0.06 * sr))
                seg_wav = wav_t[s_wav:e_wav]
                rms = float(seg_wav.pow(2).mean().sqrt().item()) if seg_wav.numel() > 0 else 0.0
                chunk_energies.append(rms)

            self.d_enc = chunk_feats[0].size(-1)
            return chunk_feats, chunk_energies

        else:
            # 轻量 Fbank 模式（10ms 帧移 -> 4x 拼接成 40ms/帧）
            fbank = torchaudio.compliance.kaldi.fbank(
                wav_t.unsqueeze(0),
                num_mel_bins=80,
                sample_frequency=16000,
                frame_length=25.0,
                frame_shift=10.0,
            )  # [T, 80]
            frames_per_chunk = max(1, int(round(chunk_ms / 10.0)))
            chunk_feats = []
            chunk_energies = []
            for start in range(0, fbank.size(0), frames_per_chunk):
                end = min(fbank.size(0), start + frames_per_chunk)
                chunk_feats.append(fbank[start:end, :].half().cpu())
                s_wav = int(start * 0.01 * sr)
                e_wav = min(wav_t.numel(), int(end * 0.01 * sr))
                seg_wav = wav_t[s_wav:e_wav]
                rms = float(seg_wav.pow(2).mean().sqrt().item()) if seg_wav.numel() > 0 else 0.0
                chunk_energies.append(rms)
            return chunk_feats, chunk_energies


def sync_dir_to_tar(local_dir: str, sync_tar: str):
    """原子化打包备份到 Google Drive（先写 .tmp 再替换，断连绝不损坏旧 tar）"""
    if not sync_tar:
        return
    os.makedirs(os.path.dirname(sync_tar), exist_ok=True)
    tmp_tar = sync_tar + ".tmp"
    subprocess.run(
        ["tar", "-cf", tmp_tar, "-C", os.path.dirname(local_dir), os.path.basename(local_dir)],
        check=True,
    )
    os.replace(tmp_tar, sync_tar)
    print(f"\n[Checkpoint] Synced cache snapshot to {sync_tar}", flush=True)


def process_split(
    aishell_dir: str,
    split: str,
    transcripts: Dict[str, str],
    extractor: StreamingEncoderExtractor,
    out_dir: str,
    chunk_ms: int,
    max_samples: int,
    sync_tar: str = "",
    sync_every: int = 2000,
):
    wav_pattern = os.path.join(aishell_dir, "wav", split, "**", "*.wav")
    wav_files = sorted(glob.glob(wav_pattern, recursive=True))
    # 固定随机种子打乱，确保子集均匀覆盖所有 340 位说话人与全部话题
    rng = random.Random(42)
    rng.shuffle(wav_files)
    if max_samples > 0:
        wav_files = wav_files[:max_samples]

    split_feat_dir = os.path.join(out_dir, f"feats_{split}")
    os.makedirs(split_feat_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, f"{split}.jsonl")

    # 断点续抽：读取已有 manifest 中已落盘的有效 utt_id
    done_ids: Set[str] = set()
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if os.path.exists(rec.get("feat_path", "")):
                        done_ids.add(rec["utt_id"])
                except Exception:
                    continue

    if len(done_ids) > 0:
        print(f"[Resume] {split}: found {len(done_ids)} already extracted utterances, resuming...")

    kept = len(done_ids)
    newly_added = 0
    from tqdm import tqdm

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for wav_path in tqdm(wav_files, desc=f"Preparing {split}"):
            utt_id = os.path.splitext(os.path.basename(wav_path))[0]
            if utt_id in done_ids or utt_id not in transcripts:
                continue
            text = transcripts[utt_id]
            chunks, energies = extractor.extract_chunks(wav_path, chunk_ms=chunk_ms)
            chunk_texts = align_text_to_chunks_by_energy(text, energies)

            feat_path = os.path.join(split_feat_dir, f"{utt_id}.pt")
            torch.save(chunks, feat_path)

            record = {
                "utt_id": utt_id,
                "feat_path": feat_path,
                "d_enc": int(chunks[0].size(-1)),
                "num_chunks": len(chunks),
                "text": text,
                "chunk_texts": chunk_texts,
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            done_ids.add(utt_id)
            kept += 1
            newly_added += 1

            if sync_tar and sync_every > 0 and (newly_added % sync_every == 0):
                mf.flush()
                sync_dir_to_tar(out_dir, sync_tar)

    if sync_tar and newly_added > 0:
        sync_dir_to_tar(out_dir, sync_tar)

    print(f"[Done] {split}: total {kept} utterances saved to {manifest_path} (+{newly_added} new)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aishell_dir", type=str, required=True, help="Path to data_aishell")
    parser.add_argument("--out_dir", type=str, required=True, help="Cache output directory")
    parser.add_argument("--backend", type=str, default="funasr", choices=["funasr", "fbank"])
    parser.add_argument("--chunk_ms", type=int, default=640, help="Streaming chunk size in ms")
    parser.add_argument("--max_train", type=int, default=5000, help="MVP subset size (0 for all 120k)")
    parser.add_argument("--max_dev", type=int, default=500, help="Dev subset size (0 for all)")
    parser.add_argument("--max_test", type=int, default=500, help="Test subset size (0 for all)")
    parser.add_argument("--sync_tar", type=str, default="", help="Optional Drive tar path for periodic backup")
    parser.add_argument("--sync_every", type=int, default=2000, help="Sync tar every N new utterances")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trans_path = os.path.join(args.aishell_dir, "transcript", "aishell_transcript_v0.8.txt")
    transcripts = load_aishell_transcripts(trans_path)
    extractor = StreamingEncoderExtractor(backend=args.backend, device=device)

    process_split(
        args.aishell_dir, "train", transcripts, extractor, args.out_dir,
        args.chunk_ms, args.max_train, args.sync_tar, args.sync_every
    )
    process_split(
        args.aishell_dir, "dev", transcripts, extractor, args.out_dir,
        args.chunk_ms, args.max_dev, args.sync_tar, args.sync_every
    )
    process_split(
        args.aishell_dir, "test", transcripts, extractor, args.out_dir,
        args.chunk_ms, args.max_test, args.sync_tar, args.sync_every
    )


if __name__ == "__main__":
    main()
