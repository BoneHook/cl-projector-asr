"""按 utt_id 核对 v5 逐句预测。使用项目 src/metrics.py 的归一化和整句对齐。"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random


FILES = {
    "C": "preds_open_merge.jsonl",
    "D1": "preds_closed_loop_scorer_only.jsonl",
    "D2": "preds_closed_loop_merge.jsonl",
}


def load_metrics(repo):
    roots = [repo] if repo else [Path.cwd(), Path(__file__).resolve().parent,
                                 Path("/content/cl-projector-asr")]
    for root in roots:
        source = root / "src" / "metrics.py"
        if source.is_file():
            spec = importlib.util.spec_from_file_location("v5_metrics", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise ValueError("找不到 src/metrics.py，请用 --repo 指定 cl-projector-asr 项目目录。")


def load_records(path):
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            uid = row["utt_id"]
            if not isinstance(uid, str) or not uid or uid in records:
                raise ValueError(f"{path.name} 第 {line_no} 行 utt_id 无效或重复：{uid!r}")
            for key in ("ref", "hyp"):
                if not isinstance(row[key], str):
                    raise ValueError(f"{uid} 的 {key} 应为字符串")
            for key in ("chunk_texts", "chunk_hyps"):
                if not isinstance(row[key], list) or not all(isinstance(s, str) for s in row[key]):
                    raise ValueError(f"{uid} 的 {key} 应为字符串列表")
            if len(row["chunk_texts"]) != len(row["chunk_hyps"]):
                raise ValueError(f"{uid} 参考块与输出块数量不一致")
            records[uid] = row
    if not records:
        raise ValueError(f"{path} 为空")
    return records


def alignment(metrics, ref, row):
    hyp = metrics.normalize_zh_text(row["hyp"])
    edits, path = metrics.levenshtein_align(ref, hyp)
    ref_ops = [op for op, r, h in path if r >= 0]
    hyp_ops = [op for op, r, h in path if h >= 0]
    return edits, Counter(op for op, _, _ in path), ref_ops, hyp_ops


def inspect_history(chunks, d2, normalized_chunks, hyp_ops, ops, tables, examples, limit):
    # 时间归属来自参考分块。输出字符的正误来自整句对齐，允许跨块延迟提交。
    ref_start = hyp_start = 0
    immediate = "首块"
    recent = "尚无提交"
    for i, (chunk, emitted) in enumerate(zip(chunks, normalized_chunks)):
        for pos in range(ref_start, ref_start + len(chunk)):
            added = ops["D2"][pos] == "D"
            for model in ("C", "D1"):
                if ops[model][pos] != "M":
                    continue
                for table, key in zip(tables, (immediate, recent)):
                    counts = table.setdefault(key, Counter())
                    counts[model] += 1
                    counts[model + "_del"] += int(added)
            if (added and ops["D1"][pos] == "M" and immediate in ("含错字", "全部匹配")
                    and len(examples[immediate]) < limit and d2["utt_id"] not in examples[immediate]):
                examples[immediate][d2["utt_id"]] = (
                    f"{d2['utt_id']}  参考第 {pos + 1} 字「{chunk[pos - ref_start]}」"
                    f"  约在第 {i + 1} 块；上一块 D2 提交「{d2['chunk_hyps'][i - 1]}」"
                    f"  | 整句参考：{d2['ref']}  | D2：{d2['hyp']}")
        ref_start += len(chunk)
        end = hyp_start + len(emitted)
        if emitted:
            immediate = "含错字" if any(op in ("S", "I") for op in hyp_ops[hyp_start:end]) else "全部匹配"
            recent = immediate
        elif d2["chunk_hyps"][i]:
            immediate = recent = "仅有归一化后为空的文本"
        else:
            immediate = "空提交"
        hyp_start = end


def paired_interval(pairs):
    rng = random.Random(42)
    estimates = []
    for _ in range(5000):
        sample = rng.choices(pairs, k=len(pairs))
        estimates.append(100 * sum(delta for _, delta in sample) / sum(n for n, _ in sample))
    estimates.sort()
    return estimates[124], estimates[4874]


def analyze(args):
    metrics = load_metrics(args.repo)
    norm = metrics.normalize_zh_text
    data = {m: load_records(args.pred_dir / name) for m, name in FILES.items()
            if m != "D2" or (args.pred_dir / name).exists()}
    ids = set(data["C"])
    for model, records in data.items():
        if set(records) != ids:
            raise ValueError(f"{model} 与 C 的 utt_id 集合有差异，共 {len(ids ^ set(records))} 条")
    totals = {model: Counter() for model in data}
    categories = ["C 替换而 D1 匹配", "C 删除而 D1 匹配", "C 匹配而 D1 出错", "D1 插入和总错均减少"]
    cases = {cat: [] for cat in categories}
    history_tables = [{}, {}]
    history_examples = {"含错字": {}, "全部匹配": {}}
    excluded, pairs = [], []
    for uid in sorted(ids):
        rows = {m: records[uid] for m, records in data.items()}
        c, d1 = rows["C"], rows["D1"]
        ref = norm(c["ref"])
        chunks = [norm(s) for s in c["chunk_texts"]]
        if "".join(chunks) != ref or any(
                norm(r["ref"]) != ref or [norm(s) for s in r["chunk_texts"]] != chunks
                for r in rows.values()):
            raise ValueError(f"{uid} 的参考文本或参考分块不一致")
        if not ref:  # 与项目评测口径一致
            continue
        stats = {m: alignment(metrics, ref, r) for m, r in rows.items()}
        for m, (_, counts, _, _) in stats.items():
            totals[m].update(counts)
        ce, cc, co, _ = stats["C"]
        de, dc, do, _ = stats["D1"]
        pairs.append((len(ref), de - ce))
        positions = [(i, a, b) for i, (a, b) in enumerate(zip(co, do))]
        selections = [
            [i for i, a, b in positions if a == "S" and b == "M"],
            [i for i, a, b in positions if a == "D" and b == "M"],
            [i for i, a, b in positions if a == "M" and b != "M"],
            ["插入 {}→{}".format(cc["I"], dc["I"])] if dc["I"] < cc["I"] and de < ce else [],
        ]
        for cat, hits in zip(categories, selections):
            if hits and len(cases[cat]) < args.examples:
                mark = "、".join(f"{i + 1}:{ref[i]}" if isinstance(i, int) else i for i in hits)
                cases[cat].append(f"{uid}  [{mark}]  整句编辑 {ce}→{de}\n"
                                  f"  参考 {c['ref']}\n  C    {c['hyp']}\n  D1   {d1['hyp']}")
        if "D2" in rows:
            d2 = rows["D2"]
            emitted = [norm(s) for s in d2["chunk_hyps"]]
            if "".join(emitted) != norm(d2["hyp"]):
                excluded.append(uid)  # 分块解码可能改变字符，不能将整句对齐强行映到物理块
                continue
            inspect_history(chunks, d2, emitted, stats["D2"][3], {m: s[2] for m, s in stats.items()},
                            history_tables, history_examples, args.examples)
    n = sum(length for length, _ in pairs)
    if not n:
        raise ValueError("没有非空参考句")
    print(f"按 utt_id 配对：{len(pairs)} 条非空参考句，{n} 个参考字")
    for model, t in totals.items():
        errors = sum(t[op] for op in "SDI")
        print(f"{model}: M/S/D/I={t['M']}/{t['S']}/{t['D']}/{t['I']}  编辑={errors}  CER={100*errors/n:.3f}%")
    low, high = paired_interval(pairs)
    delta = 100 * sum(d for _, d in pairs) / n
    print(f"D1−C CER 差 {delta:+.3f} 个百分点，逐句配对 bootstrap 95% 区间 [{low:+.3f}, {high:+.3f}]")
    for cat, items in cases.items():
        print(f"\n{cat}（按 utt_id 排序选例）")
        print("\n".join(items) or "无展示样本")
    if "D2" not in data:
        print("\n提供 preds_closed_loop_merge.jsonl 后可分析 D2 的上一块提交。")
        return
    print(f"\nD2 时序分析纳入 {len(pairs) - len(excluded)} 句；分块解码拼接不一致 {len(excluded)} 句", *excluded)
    print("分子为 D2 全句对齐删除数，分母为同层中对照正确匹配的参考字数。")
    for title, table in zip(("上一物理块提交", "最近一次非空文本提交"), history_tables):
        print(title)
        for key, counts in sorted(table.items()):
            bins = []
            for model in ("C", "D1"):
                denom, deleted = counts[model], counts[model + "_del"]
                value = f"{100*deleted/denom:.2f}%" if denom else "—"
                bins.append(f"{model} 正确→D2 删除 {deleted}/{denom} ({value})")
            print(f"  {key}: " + " | ".join(bins))
    for key, items in history_examples.items():
        print(f"\nD1 正确、D2 删除且上一物理块{key}的样本")
        print("\n".join(items.values()) or "无展示样本")
    print("漏字所在块取自能量分配的参考文字。前块有错按整句对齐中已提交文字的替换或插入判定。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path,
                        default=Path("/content/drive/MyDrive/cl_projector_asr/checkpoints_v5_clean"))
    parser.add_argument("--repo", type=Path, help="cl-projector-asr 项目根目录")
    parser.add_argument("--examples", type=int, default=2, help="每类最多展示几句")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples 需为非负整数")
    try:
        analyze(args)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"{error}\n")
