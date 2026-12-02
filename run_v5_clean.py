import json
import os
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))
from eval_diagnostic import compute_error_transitions


def run_cmd(cmd):
    print("\n[RUN]", " ".join(cmd), flush=True)
    ret = subprocess.run(cmd)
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


def main():
    train_script = os.path.join(REPO_DIR, "src", "train_eval.py")
    llm_name = os.environ.get("LLM_NAME", "Qwen/Qwen2.5-1.5B")
    epochs = os.environ.get("EPOCHS", "8")
    target_rate = os.environ.get("TARGET_RATE", "0.2797")
    cache_dir = os.environ.get("FIXED_CACHE_DIR", "/content/drive/MyDrive/cl_projector_asr/cache_v3_fixed")
    save_dir = os.environ.get("SAVE_DIR_V5", "/content/drive/MyDrive/cl_projector_asr/checkpoints_v5_clean")

    os.makedirs(save_dir, exist_ok=True)

    # 在 100% 干净标签 cache_v3_fixed 上同条件重训 C / D_scorer_only / D_full（保存逐句预测）
    modes = [
        ("C. open_merge", "open_merge"),
        ("D1. scorer_only", "closed_loop_scorer_only"),
        ("D2. closed_loop_full", "closed_loop_merge"),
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
                "--cache_dir", cache_dir,
                "--save_dir", save_dir,
                "--llm_name", llm_name,
                "--mode", mode,
                "--d_proj", "512",
                "--target_rate", target_rate,
                "--budget_lambda", "10.0",
                "--feedback_dropout", "0.30",
                "--seed", "42",
                "--epochs", epochs,
                "--batch_size", "4",
                "--grad_accum", "2",
                "--lr_proj", "1e-3",
                "--lr_lora", "2e-4",
                "--max_eval_samples", "100",
            ]
        )

    header = (
        f"{'Config (v5 Clean 8ep)':<23} | {'Dev50':<6} | {'Test CER':<8} | {'S / D / I (%)':<19} | "
        f"{'Bnd CER':<7} | {'Rate':<6} | {'Wait Mean/P95(ms)':<17} | {'tau':<4}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for label, mode in modes:
        p = os.path.join(save_dir, f"results_{mode}.json")
        if os.path.exists(p):
            d = json.load(open(p, "r", encoding="utf-8"))
            d50, t = d["dev50"], d["test"]
            sdi = f"{t['sub_rate']:.1f}/{t['del_rate']:.1f}/{t['ins_rate']:.1f}"
            wait = f"{t['wait_ms_mean']:.0f} / {t['wait_ms_p95']:.0f}"
            print(
                f"{label:<23} | {d50['cer']:<6.2f} | {t['cer']:<8.2f} | {sdi:<19} | "
                f"{t['boundary_cer']:<7.2f} | {t['avg_token_rate']:<6.4f} | {wait:<17} | {t.get('emit_threshold', 0.5):<4.2f}"
            )

    p_c = os.path.join(save_dir, "preds_open_merge.jsonl")
    if os.path.exists(p_c):
        refs, hyps_c = load_preds(p_c)
        for label, mode in [("D1. scorer_only", "closed_loop_scorer_only"), ("D2. closed_loop_full", "closed_loop_merge")]:
            p_d = os.path.join(save_dir, f"preds_{mode}.jsonl")
            if os.path.exists(p_d):
                _, hyps_d = load_preds(p_d)
                print(f"\n[Error Transition: C vs {label}]")
                print(json.dumps(compute_error_transitions(refs, hyps_c, hyps_d), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
