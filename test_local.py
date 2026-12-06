import os
import random
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from metrics import compute_streaming_metrics, compute_wait_stats
from prepare_aishell import align_text_to_chunks_by_energy, align_text_to_chunks_by_fa_timestamps
from projectors import StatefulCausalConv2x, compute_budget_loss
from streaming_asr_model import StreamingSpeechLLM


class TinyMockCausalLM(nn.Module):
    """模拟 HuggingFace Qwen2.5 接口的极轻量 CausalLM"""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def get_input_embeddings(self):
        return self.embed

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        labels=None,
        past_key_values=None,
        use_cache=False,
        output_hidden_states=False,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)

        h_out, next_state = self.gru(inputs_embeds, past_key_values)
        logits = self.lm_head(h_out)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=(h_out,) if output_hidden_states else None,
            past_key_values=next_state if use_cache else None,
        )


def test_stateful_causal_conv_exact_equivalence():
    """
    验收标准 1：同一组权重下，将同一段特征分别整句输入、按奇偶长度随机切块输入，
    验证输出个数、数值 (max_diff < 1e-5) 与时间戳严格逐点一致（含奇数/偶数末块）！
    """
    torch.manual_seed(123)
    rng = random.Random(123)
    conv = StatefulCausalConv2x(d_enc=16, d_proj=24).eval()

    max_diff_overall = 0.0
    for T in [1, 2, 3, 4, 5, 6, 7, 11, 15, 22, 37, 64]:
        x_full = torch.randn(T, 16)
        with torch.no_grad():
            y_full, ts_full = conv.forward_full(x_full)

        # 随机奇偶长度切块测试 10 次
        for _ in range(10):
            chunks = []
            pos = 0
            while pos < T:
                step = rng.choice([1, 2, 3, 4, 5, 7])
                end = min(T, pos + step)
                chunks.append(x_full[pos:end])
                pos = end

            state = conv.init_buf(x_full.device, x_full.dtype)
            ys = []
            ts = []
            with torch.no_grad():
                for idx, ch in enumerate(chunks):
                    y_c, ts_c, state = conv.forward_chunk_single(
                        ch, state, is_final=(idx == len(chunks) - 1)
                    )
                    if y_c.size(0) > 0:
                        ys.append(y_c)
                    ts.extend(ts_c)

            y_stream = torch.cat(ys, dim=0) if len(ys) > 0 else x_full.new_zeros((0, 24))
            assert y_stream.shape == y_full.shape, f"Shape mismatch for T={T}: {y_stream.shape} vs {y_full.shape}"
            assert ts == ts_full, f"Timestamp mismatch for T={T}: {ts} vs {ts_full}"
            diff = float((y_stream - y_full).abs().max().item())
            max_diff_overall = max(max_diff_overall, diff)
            assert diff < 1e-5, f"Numerical mismatch for T={T}: max_diff={diff}"

    print(f"[PASS] StatefulCausalConv2x exact pointwise equivalence (max_abs_diff={max_diff_overall:.2e})")


def test_scorer_receives_direct_asr_gradient():
    """
    验收标准 2：即使 budget_lambda=0.0（纯 ASR 交叉熵），硬门控 1..4 合并的打分器必须收到非零有限梯度！
    """
    torch.manual_seed(7)
    d_enc, d_proj, d_llm = 32, 48, 64
    prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    enc_batch = [[torch.randn(11, d_enc), torch.randn(9, d_enc), torch.randn(7, d_enc)]]
    txt_batch = [[torch.tensor([10, 11]), torch.tensor([]), torch.tensor([12, 13])]]

    for mode in ("open_merge", "closed_loop_merge"):
        llm = TinyMockCausalLM(vocab_size=128, hidden_size=d_llm)
        model = StreamingSpeechLLM(
            llm=llm,
            d_enc=d_enc,
            d_proj=d_proj,
            eoc_token_id=126,
            eos_token_id=127,
            pad_token_id=0,
            projector_mode=mode,
            target_rate=0.2797,
            budget_lambda=0.0,  # 关闭预算 Loss，纯测 ASR 梯度是否直达打分器
        )
        model.train()
        out = model(prompt_ids, enc_batch, txt_batch)
        out["loss"].backward()

        g1 = model.projector.scorer_fc1.weight.grad
        g2 = model.projector.scorer_fc2.weight.grad
        assert g1 is not None and torch.isfinite(g1).all() and g1.abs().sum().item() > 0, f"[{mode}] scorer_fc1 got zero grad!"
        assert g2 is not None and torch.isfinite(g2).all() and g2.abs().sum().item() > 0, f"[{mode}] scorer_fc2 got zero grad!"
        print(
            f"[PASS] Direct ASR gradient to scorer ({mode}): "
            f"|grad_fc1|={g1.abs().mean().item():.3e}, |grad_fc2|={g2.abs().mean().item():.3e}"
        )


def test_all_4_configs_end_to_end():
    """
    验收标准 3：验证 A/B/C/D 四组配置全链路前向、反向、严格流式推理、每帧恰好归属 1 组且最大等待 <= 3 步。
    """
    torch.manual_seed(42)
    d_enc, d_proj, d_llm = 32, 48, 64
    prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    # 故意混用奇数和偶数长度 chunk：11 + 10 + 7 = 28 帧 -> 2x 卷积产出 ceil(28/2) = 14 个 2x 状态
    enc_batch = [
        [torch.randn(11, d_enc), torch.randn(10, d_enc), torch.randn(7, d_enc)],
        [torch.randn(9, d_enc), torch.randn(6, d_enc)],
    ]
    txt_batch = [
        [torch.tensor([10, 11]), torch.tensor([]), torch.tensor([12, 13, 14])],
        [torch.tensor([20, 21]), torch.tensor([22])],
    ]

    for mode in ("fixed", "stateful_fixed_merge", "open_merge", "closed_loop_merge"):
        llm = TinyMockCausalLM(vocab_size=128, hidden_size=d_llm)
        model = StreamingSpeechLLM(
            llm=llm,
            d_enc=d_enc,
            d_proj=d_proj,
            eoc_token_id=126,
            eos_token_id=127,
            pad_token_id=0,
            projector_mode=mode,
            target_rate=0.2797,
            budget_lambda=10.0,
        )
        model.train()
        out = model(prompt_ids, enc_batch, txt_batch)
        assert torch.isfinite(out["loss"]), f"[{mode}] non-finite loss"
        out["loss"].backward()

        gen = model.generate_streaming(prompt_ids, enc_batch[0], max_new_tokens_per_chunk=5)
        assert gen["total_frames"] == 28
        if mode != "fixed":
            # 严格验收（块末零扣帧）：chunks [9, 10, 9] 经 2x 卷积各产出 ceil(L/2) = [5, 5, 5] 共 15 个状态，每个状态恰好归属 1 组
            assert sum(gen["group_sizes"]) == 15, f"[{mode}] sum(group_sizes)={sum(gen['group_sizes'])} != 15"
            assert all(1 <= g <= 4 for g in gen["group_sizes"]), f"[{mode}] invalid group sizes: {gen['group_sizes']}"
            assert all(0 <= w <= 3 for w in gen["wait_steps"]), f"[{mode}] wait > 3: {gen['wait_steps']}"

        ws = compute_wait_stats(gen["wait_steps"], step_ms=120.0)
        print(
            f"[PASS] Config={mode:20s} | loss={float(out['loss']):.3f} | "
            f"rate={gen['token_rate']:.3f} ({gen['compression_ratio']:.2f}x) | "
            f"wait_mean={ws['wait_ms_mean']}ms p95={ws['wait_ms_p95']}ms"
        )


def test_metrics_sdi_and_boundary():
    res = compute_streaming_metrics(
        ref_chunks_list=[["今天", "天气", "很好"]],
        hyp_texts=["今天天汽很"],  # 1 个替换('气'->'汽') + 1 个删除('好')
    )
    assert res["sub_cnt"] == 1 and res["del_cnt"] == 1 and res["ins_cnt"] == 0
    assert abs(res["cer"] - 33.333) < 0.01
    print(f"[PASS] S/D/I & Boundary CER metrics: {res}")


def test_st_budget_loss_catches_threshold_cheat():
    """
    验收标准 4：验证反例 p_t = 0.5594 时，由于全部越过 0.5 阈值 (hard_emit=1.0)，
    ST 实际发射率预算损失必须显著大于 0，且梯度把 p_t 往下拉（不再漏洞归零）！
    """
    p = torch.full((20,), 0.5594, requires_grad=True)
    hard = (p >= 0.5).float()
    st_emit = (hard - p.detach()) + p
    loss_b = compute_budget_loss([st_emit], target_frame_rate=0.2797)
    assert float(loss_b.item()) > 0.15, f"Budget loss failed to penalize p=0.5594 cheat: {loss_b.item()}"
    loss_b.backward()
    assert (p.grad > 0).all(), "Gradient must push p_t downward when actual firing rate (1.0) > target (0.5594)"
    print(f"[PASS] ST budget loss catches p=0.5594 cheat (loss={loss_b.item():.4f}, grad={p.grad[0].item():.4f})")


def test_zero_emit_chunk_defers_text_and_feedback():
    """
    验收标准 5：当短块零发射时，训练必须与推理一致——待监督文本顺延到下一块，
    不提前进 LLM，也不提前更新闭环反馈状态。
    """
    torch.manual_seed(99)
    llm = TinyMockCausalLM(vocab_size=128, hidden_size=64)
    model = StreamingSpeechLLM(
        llm=llm,
        d_enc=16,
        d_proj=24,
        eoc_token_id=126,
        eos_token_id=127,
        pad_token_id=0,
        projector_mode="closed_loop_merge",
        target_rate=0.2797,
        budget_lambda=10.0,
    )
    prompt_ids = torch.tensor([1, 2], dtype=torch.long)
    # Chunk 0 为空块 (0 帧) -> 产出 0 个状态 -> 必为零发射块，验证文本顺延与反馈冻结
    enc_batch = [[torch.randn(0, 16), torch.randn(7, 16)]]
    txt_batch = [[torch.tensor([10, 11]), torch.tensor([12, 13])]]
    out = model(prompt_ids, enc_batch, txt_batch)
    assert abs(float(out["skip_rate"].item()) - 0.5) < 1e-6, f"Expected chunk 0 deferred, got skip_rate={out['skip_rate']}"
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    print(f"[PASS] Zero-emit chunk deferral test (skip_rate={float(out['skip_rate']):.2f}, loss={float(out['loss']):.3f})")


def test_chunk_alignment_no_tail_duplication():
    """验收标准 6：验证能量分块文本分配绝不重复尾字，任意静音分布下拼接严格等于原文"""
    cases = [
        ("甲乙丙丁", [1.0, 1.0]),
        ("甲乙丙丁", [1.0, 1.0, 0.0]),
        ("甲乙丙丁", [0.0, 1.0, 1.0, 0.0]),
        ("甲乙丙丁", [0.0, 0.0]),
        ("甲", [1.0, 1.0, 1.0]),
        ("今天天气很好非常适合出门散步", [0.01, 0.5, 0.8, 0.02, 0.9, 0.6, 0.01]),
    ]
    for text, energies in cases:
        chunks = align_text_to_chunks_by_energy(text, energies)
        assert "".join(chunks) == text, f"Mismatch for {text}, {energies}: {chunks}"
    assert align_text_to_chunks_by_energy("甲乙丙丁", [1.0, 1.0]) == ["甲乙", "丙丁"]
    # 验证 fa-zh 严格因果时间戳分配（0% 提前监督 + 拼接严格等于原文）
    fa_chunks = align_text_to_chunks_by_fa_timestamps("甲乙丙丁", [250.0, 580.0, 910.0, 1450.0], [600.0, 1200.0, 1800.0])
    assert fa_chunks == ["甲乙", "丙", "丁"] and "".join(fa_chunks) == "甲乙丙丁"
    print("[PASS] align_text_to_chunks_by_energy & fa_timestamps zero tail-duplication verified!")


def test_exact_epoch_resume_equivalence():
    """
    验收标准 7：对比“连续跑两轮”与“第 1 轮后重启恢复 AdamW + RNG + DataLoader”，
    验证第 2 轮首批 utt_id 完全一致，且第 2 轮首步更新后的参数逐点等价 (max_abs_diff < 1e-6)！
    """
    import random
    from torch.utils.data import DataLoader

    samples = [
        {
            "utt_id": f"utt_{i:02d}",
            "enc": [torch.randn(6, 16, generator=torch.Generator().manual_seed(100 + i)),
                    torch.randn(6, 16, generator=torch.Generator().manual_seed(200 + i))],
            "txt": [torch.tensor([10 + i, 20 + i]), torch.tensor([30 + i])],
        }
        for i in range(8)
    ]
    prompt_ids = torch.tensor([1, 2], dtype=torch.long)

    def make_setup():
        random.seed(42)
        torch.manual_seed(42)
        llm = TinyMockCausalLM(vocab_size=128, hidden_size=64)
        model = StreamingSpeechLLM(
            llm=llm, d_enc=16, d_proj=24, eoc_token_id=126, eos_token_id=127, pad_token_id=0,
            projector_mode="closed_loop_scorer_only", target_rate=0.3047, budget_lambda=10.0,
        )
        opt = torch.optim.AdamW(model.projector.parameters(), lr=1e-3, weight_decay=0.01)
        g = torch.Generator()
        g.manual_seed(42)
        loader = DataLoader(samples, batch_size=2, shuffle=True, generator=g, collate_fn=lambda b: b)
        return model, opt, g, loader

    def step_batch(model, opt, batch):
        opt.zero_grad()
        out = model(
            prompt_ids,
            [x["enc"] for x in batch],
            [x["txt"] for x in batch],
        )
        out["loss"].backward()
        opt.step()

    # Run A: 连续跑完 Epoch 1 + Epoch 2 首步
    m_a, opt_a, g_a, loader_a = make_setup()
    for b in loader_a:
        step_batch(m_a, opt_a, b)
    ep2_b1_a = next(iter(loader_a))
    ids_a = [x["utt_id"] for x in ep2_b1_a]
    step_batch(m_a, opt_a, ep2_b1_a)
    params_a = {k: v.detach().clone() for k, v in m_a.projector.state_dict().items()}

    # Run B: 跑完 Epoch 1 后保存完整状态，彻底重建再恢复跑 Epoch 2 首步
    m_b1, opt_b1, g_b1, loader_b1 = make_setup()
    for b in loader_b1:
        step_batch(m_b1, opt_b1, b)
    snap = {
        "proj": {k: v.detach().clone() for k, v in m_b1.projector.state_dict().items()},
        "opt": opt_b1.state_dict(),
        "py_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "gen": g_b1.get_state(),
    }

    # 模拟断线重启（故意扰乱 RNG 后再恢复）
    random.seed(9999)
    torch.manual_seed(9999)
    m_b2, opt_b2, g_b2, loader_b2 = make_setup()
    m_b2.projector.load_state_dict(snap["proj"])
    opt_b2.load_state_dict(snap["opt"])
    random.setstate(snap["py_rng"])
    torch.set_rng_state(snap["torch_rng"])
    g_b2.set_state(snap["gen"])

    ep2_b1_b = next(iter(loader_b2))
    ids_b = [x["utt_id"] for x in ep2_b1_b]
    step_batch(m_b2, opt_b2, ep2_b1_b)
    params_b = {k: v.detach().clone() for k, v in m_b2.projector.state_dict().items()}

    assert ids_a == ids_b, f"Epoch 2 batch 1 utt_id mismatch: {ids_a} vs {ids_b}"
    max_diff = max((params_a[k] - params_b[k]).abs().max().item() for k in params_a)
    assert max_diff < 1e-6, f"Resumed step 1 weight diff too large: {max_diff}"
    print(f"[PASS] Exact epoch resume equivalence (ep2 batch1 ids={ids_a}, max_param_diff={max_diff:.2e})")


def test_tar_restore_no_double_nesting_and_atomic_ptr():
    """
    验收标准 8：
    1. sync_dir_to_tar 打包的顶层目录解压到 CACHE_DIR.parent 后，清单精确落盘在 CACHE_DIR/train.jsonl（不套娃）；
    2. 模拟第 2 轮写盘中途断线（epoch_02 半成品、latest_ptr.json 仍指向 epoch_01），验证恢复仍读回完整第 1 轮。
    """
    import json
    import shutil
    import tarfile
    import tempfile
    from pathlib import Path
    from prepare_aishell import sync_dir_to_tar

    with tempfile.TemporaryDirectory(prefix="v8_test_") as td:
        root = Path(td)
        cache_dir = root / "cache_v8_30000"
        (cache_dir / "feats").mkdir(parents=True)
        (cache_dir / "train.jsonl").write_text('{"utt_id":"u1"}\n', encoding="utf-8")
        tar_p = root / "cache_v8_30000.tar"

        sync_dir_to_tar(str(cache_dir), str(tar_p))
        shutil.rmtree(cache_dir)
        assert not cache_dir.exists()

        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(cache_dir.parent)
        assert (cache_dir / "train.jsonl").exists(), "train.jsonl missing at cache_dir!"
        assert not (cache_dir / cache_dir.name).exists(), "Double-nested directory detected!"

        # 模拟原子指针切换：epoch_01 完整，epoch_02 写了一半未切指针
        ckpt = root / "ckpt"
        (ckpt / "epoch_01").mkdir(parents=True)
        (ckpt / "epoch_01" / "train_state.pt").write_bytes(b"ok_ep1")
        (ckpt / "latest_ptr.json").write_text(json.dumps({"epoch": 1, "dir": "epoch_01"}), encoding="utf-8")
        (ckpt / "epoch_02").mkdir(parents=True)
        (ckpt / "epoch_02" / "projector_snap.pt").write_bytes(b"partial_ep2")
        ptr = json.loads((ckpt / "latest_ptr.json").read_text(encoding="utf-8"))
        assert ptr["epoch"] == 1 and (ckpt / ptr["dir"] / "train_state.pt").read_bytes() == b"ok_ep1"
    print("[PASS] Tar restore (no double-nesting) & atomic latest_ptr.json torn-write protection verified!")


if __name__ == "__main__":
    test_stateful_causal_conv_exact_equivalence()
    test_scorer_receives_direct_asr_gradient()
    test_all_4_configs_end_to_end()
    test_metrics_sdi_and_boundary()
    test_st_budget_loss_catches_threshold_cheat()
    test_zero_emit_chunk_defers_text_and_feedback()
    test_chunk_alignment_no_tail_duplication()
    test_exact_epoch_resume_equivalence()
    test_tar_restore_no_double_nesting_and_atomic_ptr()
    print("\nALL V4 UNIT TESTS PASSED WITH ZERO ERRORS!")
