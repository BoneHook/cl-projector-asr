"""
v6 扩数据规模单变量实验（30,000 条训练 / 500 条验证 / 1,000 条测试）：
- 严格保留与 v5 完全一致的（已修复无尾字重复的）能量对齐方式、模型结构与超参；
- 唯一变量：训练数据规模从 6,000 条扩大 5 倍至 30,000 条（测试集扩大至 1,000 句）；
- 特征提取至 Colab 本地高速 SSD 并自动打包单份 tar 备份至 Google Drive，兼顾极速 I/O 与断连安全；
- 依次运行干净版 A (fixed) / C (open_merge) / D1 (closed_loop_scorer_only)，
  输出完整对比表及 D1-A / C-A / D1-C 三组逐句配对 Bootstrap 95% 置信区间。
"""

import json
import os
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))
from eval_v5_holdout200 import paired_bootstrap_ci


def run_cmd(cmd, shell: bool = False):
    print("\n[RUN]", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    ret = subprocess.run(cmd, shell=shell)
    if ret.returncode != 0:
        sys.exit(ret.returncode)


def load_preds(path):
    refs, hyps = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                refs.append(r["ref"])
                hyps.append(r["hyp"])
    return refs, hyps


def _count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def ensure_aishell_and_cache(
    aishell_dir: str,
    local_cache: str,
    drive_tar: str,
    max_train: int,
    max_dev: int,
    max_test: int,
):
    # 1. 若本地 SSD 尚未解压但 Google Drive 已有部分或完整 tar 备份，先恢复到本地 SSD 支持断点续抽
    if not os.path.exists(os.path.join(local_cache, "train.jsonl")) and os.path.exists(drive_tar):
        print(f"[Cache] Restoring {drive_tar} to local SSD...")
        os.makedirs(os.path.dirname(local_cache), exist_ok=True)
        run_cmd(["tar", "-xf", drive_tar, "-C", os.path.dirname(local_cache)])

    # 2. 检查 train / dev / test 是否已全部抽完（允许极少数缺失 transcript 的偏差）
    n_tr = _count_lines(os.path.join(local_cache, "train.jsonl"))
    n_dv = _count_lines(os.path.join(local_cache, "dev.jsonl"))
    n_te = _count_lines(os.path.join(local_cache, "test.jsonl"))
    train_ok = (n_tr >= max_train - 100) if max_train > 0 else (n_tr >= 119000)
    dev_ok = (n_dv >= max_dev - 10) if max_dev > 0 else (n_dv >= 14000)
    test_ok = (n_te >= max_test - 10) if max_test > 0 else (n_te >= 7000)

    if train_ok and dev_ok and test_ok:
        print(f"[Cache] Complete cache ready in {local_cache} (train={n_tr}, dev={n_dv}, test={n_te})")
        return

    print(f"[Cache] Partial or empty cache (train={n_tr}/{max_train}, dev={n_dv}/{max_dev}, test={n_te}/{max_test}), resuming...")

    # 3. 确保 AISHELL-1 原始音频已通过 HuggingFace CDN 高速下载解压到本地 SSD（100~300 MB/s）
    if not os.path.exists(os.path.join(aishell_dir, "wav", "train")):
        print("[Data] Downloading AISHELL/AISHELL-1 from HuggingFace Hub (fast CDN)...")
        os.makedirs("/content/data", exist_ok=True)
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="AISHELL/AISHELL-1",
            repo_type="dataset",
            local_dir="/content/data",
            allow_patterns=["data_aishell/**"],
        )
        wav_dir = os.path.join(aishell_dir, "wav")
        if os.path.exists(wav_dir) and not os.path.exists(os.path.join(wav_dir, "train")):
            run_cmd(
                f'cd "{wav_dir}" && for f in *.tar.gz; do [ -e "$f" ] && tar -xzf "$f" && rm -f "$f"; done',
                shell=True,
            )

    # 4. 断点续抽流式 Paraformer 特征到本地高速 SSD，每 2000 条自动原子备份一次到 Drive tar
    prep_script = os.path.join(REPO_DIR, "src", "prepare_aishell.py")
    run_cmd(
        [
            sys.executable,
            prep_script,
            "--aishell_dir", aishell_dir,
            "--out_dir", local_cache,
            "--backend", "funasr",
            "--chunk_ms", "640",
            "--max_train", str(max_train),
            "--max_dev", str(max_dev),
            "--max_test", str(max_test),
            "--sync_tar", drive_tar,
            "--sync_every", "2000",
        ]
    )


def main():
    train_script = os.path.join(REPO_DIR, "src", "train_eval.py")
    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
    epochs = os.environ.get("EPOCHS", "4")
    target_rate = os.environ.get("TARGET_RATE", "0.2797")
    max_train = int(os.environ.get("MAX_TRAIN", "30000"))
    max_dev = int(os.environ.get("MAX_DEV", "500"))
    max_test = int(os.environ.get("MAX_TEST", "1000"))

    aishell_dir = "/content/data/data_aishell"
    local_cache = f"/content/data/cache_v6_{max_train}"
    drive_tar = f"/content/drive/MyDrive/cl_projector_asr/cache_v6_{max_train}.tar"
    save_dir = os.environ.get(
        "SAVE_DIR_V6", f"/content/drive/MyDrive/cl_projector_asr/checkpoints_v6_{max_train}"
    )
    os.makedirs(save_dir, exist_ok=True)

    ensure_aishell_and_cache(
        aishell_dir=aishell_dir,
        local_cache=local_cache,
        drive_tar=drive_tar,
        max_train=max_train,
        max_dev=max_dev,
        max_test=max_test,
    )

    modes = [
        ("A. fixed", "fixed"),
        ("C. open_merge", "open_merge"),
        ("D1. scorer_only", "closed_loop_scorer_only"),
    ]

    for _, mode in modes:
        res_file = os.path.join(save_dir, f"results_{mode}.json")
        if os.path.exists(res_file):
            print(f"[SKIP] {mode} already finished: {res_file}")
            continue
        run_cmd(
            [
                sys.executable,
                train_script,
                "--cache_dir", local_cache,
                "--save_dir", save_dir,
                "--llm_name", llm_name,
                "--mode", mode,
                "--d_proj", "512",
                "--downsample_rate", "4",
                "--target_rate", target_rate,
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

    header = (
        f"{'Config (v6 30k Scale)':<22} | {'Dev50':<6} | {'Test CER':<8} | {'S / D / I (%)':<19} | "
        f"{'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95':<13} | {'RTF':<5}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for label, mode in modes:
        p = os.path.join(save_dir, f"results_{mode}.json")
        if os.path.exists(p):
            d = json.load(open(p, "r", encoding="utf-8"))
            d50, t = d["dev50"], d["test"]
            sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
            wait = f"{t['wait_ms_mean']:.0f}/{t['wait_ms_p95']:.0f}ms"
            print(
                f"{label:<22} | {d50['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<19} | "
                f"{t['boundary_cer']:<7.2f} | {t['avg_token_rate']:<6.4f} | {wait:<13} | {t['decode_rtf']:<5.3f}"
            )

    # 输出三组配对 Bootstrap 95% 置信区间
    preds = {}
    refs = None
    for _, mode in modes:
        p = os.path.join(save_dir, f"preds_{mode}.jsonl")
        if os.path.exists(p):
            r, h = load_preds(p)
            refs = r
            preds[mode] = h

    if refs is not None:
        print(f"\n[v6 Test ({len(refs)} utts) Paired Bootstrap 95% CI]")
        for name, a_key, b_key in [
            ("C  - A ", "open_merge", "fixed"),
            ("D1 - A ", "closed_loop_scorer_only", "fixed"),
            ("D1 - C ", "closed_loop_scorer_only", "open_merge"),
        ]:
            if a_key in preds and b_key in preds:
                delta, lo, hi = paired_bootstrap_ci(refs, preds[a_key], preds[b_key])
                print(f"  {name} CER diff: {delta:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
