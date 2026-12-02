import json
import os

ROOT = r"d:\merge_1\cl_projector_asr"
SRC = os.path.join(ROOT, "src")


def read_src(name: str) -> str:
    with open(os.path.join(SRC, name), "r", encoding="utf-8") as f:
        return f.read()


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code_cell(code: str):
    lines = code.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


cells = [
    md_cell(
        """# CL-Projector v4: 严谨四组对照实验（A → B → C → D）

本笔记本**直接复用 Google Drive 中已缓存的 `cache_v3`（6000 条全说话人特征，无需重新下载/抽特征）**，严格按以下 4 组对照依次执行：
- **Config A (`fixed`)**：成对恢复 v3 最佳轮次的 `projector_best + lora_best`，在 50 句 Dev 上核验是否复现 `46.957%` CER 并建立可信基线（实测 `token_rate ≈ 0.2797`）
- **Config B (`stateful_fixed_merge`)**：2× 逐点等价有状态因果卷积（`k=4, s=2`）+ 固定 2 步合并（验证底座）
- **Config C (`open_merge`)**：同一 2× 卷积 + 纯声学动态合并（每组 1..4 步、零丢帧、预算对齐 `0.2797`）
- **Config D (`closed_loop_merge`)**：Config C + **仅读取历史已提交 LLM 隐藏态**的 FiLM 闭环调制

最终统一汇报：**CER + S/D/I 分解、Boundary-Char CER、实际 Token Rate、合并等待时间 Mean/P95 (ms)、解码 RTF**。
"""
    ),
    md_cell("## 1. 检查 GPU 并挂载 Google Drive"),
    code_cell(
        """!nvidia-smi

from google.colab import drive
drive.mount('/content/drive')

import os
PROJ_DIR = '/content/drive/MyDrive/cl_projector_asr'
os.makedirs(f'{PROJ_DIR}/src', exist_ok=True)
os.makedirs(f'{PROJ_DIR}/checkpoints_v4', exist_ok=True)
os.makedirs('/content/data', exist_ok=True)
print('Project ready at:', PROJ_DIR)"""
    ),
    md_cell("## 2. 安装实验依赖（已自动卸载冲突的 torchao）"),
    code_cell(
        """!pip uninstall -y -q torchao
!pip install -q torch torchaudio transformers accelerate peft bitsandbytes
!pip install -q funasr modelscope soundfile librosa jiwer tqdm"""
    ),
    md_cell("## 3. 写入经过本地逐点等价与梯度测试的 v4 源码到 Google Drive"),
]

for fname in [
    "projectors.py",
    "streaming_asr_model.py",
    "metrics.py",
    "prepare_aishell.py",
    "train_eval.py",
]:
    code = f"%%writefile /content/drive/MyDrive/cl_projector_asr/src/{fname}\n" + read_src(fname)
    cells.append(code_cell(code))

cells.extend(
    [
        md_cell("## 4. 校验 `cache_v3` 是否已就绪（直接复用，免下载免抽特征）"),
        code_cell(
            """import os, json
CACHE_DIR = "/content/drive/MyDrive/cl_projector_asr/cache_v3"
for split in ["train", "dev", "test"]:
    p = f"{CACHE_DIR}/{split}.jsonl"
    assert os.path.exists(p), f"Missing {p}! Please ensure cache_v3 exists."
    with open(p, "r", encoding="utf-8") as f:
        n = sum(1 for _ in f)
    print(f"[OK] {split}.jsonl: {n} utterances")"""
        ),
        md_cell(
            """## 5. 全自动依次运行四组对照（A → B → C → D，已完成自动跳过）
> - **Config A** 若检测到 `checkpoints_v3/fixed` 已存在，直接成对加载 `projector_best + lora_best` 复现评测（仅需 3 分钟）；
> - **Config B / C / D** 统一对齐 Config A 的实测帧级 token rate `0.2797`（3.58×）。"""
        ),
        code_cell(
            """import os

LLM_NAME = "Qwen/Qwen2.5-1.5B"
EPOCHS = 5
TARGET_RATE = 0.2797  # 严格对齐 Config A (fixed) 实测帧级 token rate
CACHE_DIR = "/content/drive/MyDrive/cl_projector_asr/cache_v3"
SAVE_DIR = "/content/drive/MyDrive/cl_projector_asr/checkpoints_v4"
V3_FIXED_DIR = "/content/drive/MyDrive/cl_projector_asr/checkpoints_v3/fixed"

# --- Config A: 优先成对恢复 v3 fixed 最佳轮次复现评测 ---
res_a = f"{SAVE_DIR}/results_fixed.json"
if os.path.exists(res_a):
    print(f"[SKIP] Config A (fixed) already finished ({res_a}).")
elif os.path.exists(f"{V3_FIXED_DIR}/projector_best.pt") and os.path.exists(f"{V3_FIXED_DIR}/lora_best"):
    print("\\n==================== Config A: Eval v3 fixed (matched projector_best + lora_best) ====================")
    !python /content/drive/MyDrive/cl_projector_asr/src/train_eval.py \\
        --cache_dir {CACHE_DIR} \\
        --save_dir {SAVE_DIR} \\
        --llm_name {LLM_NAME} \\
        --mode fixed \\
        --d_proj 512 \\
        --downsample_rate 4 \\
        --max_eval_samples 100 \\
        --eval_only_dir {V3_FIXED_DIR}
else:
    print("\\n==================== Config A: Train fixed from scratch ====================")
    !python /content/drive/MyDrive/cl_projector_asr/src/train_eval.py \\
        --cache_dir {CACHE_DIR} \\
        --save_dir {SAVE_DIR} \\
        --llm_name {LLM_NAME} \\
        --mode fixed \\
        --d_proj 512 \\
        --downsample_rate 4 \\
        --epochs {EPOCHS} \\
        --batch_size 4 \\
        --grad_accum 2 \\
        --lr_proj 1e-3 \\
        --lr_lora 2e-4 \\
        --max_eval_samples 100

# --- Config B / C / D ---
for MODE in ["stateful_fixed_merge", "open_merge", "closed_loop_merge"]:
    res_file = f"{SAVE_DIR}/results_{MODE}.json"
    if os.path.exists(res_file):
        print(f"[SKIP] {MODE} already finished ({res_file}).")
        continue
    print(f"\\n==================== Running Mode: {MODE} ====================")
    !python /content/drive/MyDrive/cl_projector_asr/src/train_eval.py \\
        --cache_dir {CACHE_DIR} \\
        --save_dir {SAVE_DIR} \\
        --llm_name {LLM_NAME} \\
        --mode {MODE} \\
        --d_proj 512 \\
        --target_rate {TARGET_RATE} \\
        --budget_lambda 10.0 \\
        --epochs {EPOCHS} \\
        --batch_size 4 \\
        --grad_accum 2 \\
        --lr_proj 1e-3 \\
        --lr_lora 2e-4 \\
        --max_eval_samples 100"""
        ),
        md_cell("## 6. 汇总打印 v4 四组对照主表（CER + S/D/I + Wait Mean/P95 + RTF）"),
        code_cell(
            """import json, os

save_dir = "/content/drive/MyDrive/cl_projector_asr/checkpoints_v4"
header = (
    f"{'Config':<22} | {'Dev50':<6} | {'Test CER':<8} | {'S / D / I (%)':<19} | "
    f"{'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95(ms)':<17} | {'RTF':<5}"
)
print(header)
print("-" * len(header))

modes = [
    ("A. fixed", "fixed"),
    ("B. stateful_fixed", "stateful_fixed_merge"),
    ("C. open_merge", "open_merge"),
    ("D. closed_loop_merge", "closed_loop_merge"),
]

for label, mode in modes:
    p = os.path.join(save_dir, f"results_{mode}.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        d50 = data["dev50"]
        t = data["test"]
        sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
        wait = f"{t['wait_ms_mean']:.0f} / {t['wait_ms_p95']:.0f}"
        print(
            f"{label:<22} | {d50['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<19} | "
            f"{t['boundary_cer']:<7.2f} | {t['avg_token_rate']:<6.4f} | {wait:<17} | {t['decode_rtf']:<5.3f}"
        )
    else:
        print(f"{label:<22} | (not found)")"""
        ),
    ]
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
        "accelerator": "GPU",
    },
    "cells": cells,
}

out_path = os.path.join(ROOT, "CL_Projector_Colab_Run.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print("Successfully generated v4 notebook:", out_path)
