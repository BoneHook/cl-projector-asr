import json
import os
import subprocess
import sys


def run_cmd(cmd):
    print("\n[RUN]", " ".join(cmd), flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        sys.exit(ret.returncode)


def main():
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    train_script = os.path.join(repo_dir, "src", "train_eval.py")

    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
    epochs = os.environ.get("EPOCHS", "5")
    target_rate = os.environ.get("TARGET_RATE", "0.2797")
    cache_dir = os.environ.get("CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3")
    save_dir = os.environ.get("SAVE_DIR", "/content/drive/MyDrive/cl_projector_asr/checkpoints_v4")
    v3_fixed_dir = os.environ.get("V3_FIXED_DIR", "/content/drive/MyDrive/cl_projector_asr/checkpoints_v3/fixed")

    os.makedirs(save_dir, exist_ok=True)

    # 1. Config A: 优先成对恢复 v3 fixed 最佳轮次复现评测
    res_a = os.path.join(save_dir, "results_fixed.json")
    if os.path.exists(res_a):
        print(f"[SKIP] Config A (fixed) already finished: {res_a}")
    elif os.path.exists(os.path.join(v3_fixed_dir, "projector_best.pt")) and os.path.exists(
        os.path.join(v3_fixed_dir, "lora_best")
    ):
        run_cmd(
            [
                sys.executable,
                train_script,
                "--cache_dir", cache_dir,
                "--save_dir", save_dir,
                "--llm_name", llm_name,
                "--mode", "fixed",
                "--d_proj", "512",
                "--downsample_rate", "4",
                "--max_eval_samples", "100",
                "--eval_only_dir", v3_fixed_dir,
            ]
        )
    else:
        run_cmd(
            [
                sys.executable,
                train_script,
                "--cache_dir", cache_dir,
                "--save_dir", save_dir,
                "--llm_name", llm_name,
                "--mode", "fixed",
                "--d_proj", "512",
                "--downsample_rate", "4",
                "--epochs", epochs,
                "--batch_size", "4",
                "--grad_accum", "2",
                "--lr_proj", "1e-3",
                "--lr_lora", "2e-4",
                "--max_eval_samples", "100",
            ]
        )

    # 2. Config B / C / D
    for mode in ["stateful_fixed_merge", "open_merge", "closed_loop_merge"]:
        res_file = os.path.join(save_dir, f"results_{mode}.json")
        if os.path.exists(res_file):
            print(f"[SKIP] {mode} already finished: {res_file}")
            continue
        run_cmd(
            [
                sys.executable,
                train_script,
                "--cache_dir", cache_dir,
                "--save_dir", save_dir,
                "--llm_name", llm_name,
                "--mode", mode,
                "--d_proj", "512",
                "--target_rate", target_rate,
                "--budget_lambda", "10.0",
                "--epochs", epochs,
                "--batch_size", "4",
                "--grad_accum", "2",
                "--lr_proj", "1e-3",
                "--lr_lora", "2e-4",
                "--max_eval_samples", "100",
            ]
        )

    # 3. 汇总打印四组对照主表
    header = (
        f"{'Config':<22} | {'Dev50':<6} | {'Test CER':<8} | {'S / D / I (%)':<19} | "
        f"{'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95(ms)':<17} | {'RTF':<5}"
    )
    print("\n" + header)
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
                d = json.load(f)
            d50, t = d["dev50"], d["test"]
            sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
            wait = f"{t['wait_ms_mean']:.0f} / {t['wait_ms_p95']:.0f}"
            print(
                f"{label:<22} | {d50['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<19} | "
                f"{t['boundary_cer']:<7.2f} | {t['avg_token_rate']:<6.4f} | {wait:<17} | {t['decode_rtf']:<5.3f}"
            )
        else:
            print(f"{label:<22} | (not found)")


if __name__ == "__main__":
    main()
