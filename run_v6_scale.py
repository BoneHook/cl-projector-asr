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


def ensure_aishell_and_cache(
    aishell_dir: str,
    local_cache: str,
    drive_tar: str,
    max_train: int,
    max_dev: int,
    max_test: int,
):
    # 1. 若本地 SSD 已有特征缓存，直接使用
    if os.path.exists(os.path.join(local_cache, "train.jsonl")) and os.path.exists(
        os.path.join(local_cache, "test.jsonl")
    ):
        print(f"[Cache] Local SSD cache ready: {local_cache}")
        return

    # 2. 若 Google Drive 已有打包好的单份 tar 缓存，15 秒极速解压到本地 SSD
    if os.path.exists(drive_tar):
        print(f"[Cache] Restoring {drive_tar} to local SSD...")
        os.makedirs(os.path.dirname(local_cache), exist_ok=True)
        run_cmd(["tar", "-xf", drive_tar, "-C", os.path.dirname(local_cache)])
        if os.path.exists(os.path.join(local_cache, "train.jsonl")):
            print(f"[Cache] Restored successfully to {local_cache}")
            return

    # 3. 确保 AISHELL-1 原始音频已下载解压到本地 SSD
    if not os.path.exists(os.path.join(aishell_dir, "wav", "train")):
        print("[Data] Downloading AISHELL-1 with 16-thread aria2c...")
        dl_cmd = (
            "apt-get -qq update && apt-get -qq install -y aria2 && "
            "mkdir -p /content/data && "
            "aria2c -c -x 16 -s 16 --connect-timeout=15 --timeout=30 --summary-interval=15 --console-log-level=warn "
            "-d /content/data -o data_aishell.tgz "
            "https://us.openslr.org/resources/33/data_aishell.tgz "
            "https://openslr.elda.org/resources/33/data_aishell.tgz "
            "https://openslr.magicdatatech.com/resources/33/data_aishell.tgz && "
            "tar -xzf /content/data/data_aishell.tgz -C /content/data/ && "
            "cd /content/data/data_aishell/wav && for f in *.tar.gz; do tar -xzf \"$f\" && rm -f \"$f\"; done"
        )
        run_cmd(dl_cmd, shell=True)

    # 4. 提取 30,000 条流式 Paraformer 特征到本地高速 SSD（保留已修复的能量对齐，严格单变量）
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
        ]
    )

    # 5. 打包成单份 tar 备份到 Google Drive（避开 Drive 小文件限速，断连秒恢复）
    print(f"[Backup] Archiving {local_cache} -> {drive_tar} ...")
    os.makedirs(os.path.dirname(drive_tar), exist_ok=True)
    run_cmd(
        [
            "tar",
            "-cf",
            drive_tar,
            "-C",
            os.path.dirname(local_cache),
            os.path.basename(local_cache),
        ]
    )
    print(f"[Backup] Saved single-file cache archive: {drive_tar}")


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
