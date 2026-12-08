import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedStreamingProjector(nn.Module):
    """
    Config A (fixed): 原版无状态固定倍率流式下采样基线 (Conv1d k=4, s=4 + MLP)
    用于在修复 lora_best 重载后复现并锁定基准性能 (实测 token_rate ≈ 0.2797 / 3.58x)。
    """

    def __init__(
        self,
        d_enc: int,
        d_proj: int,
        d_llm: int,
        downsample_rate: int = 4,
    ):
        super().__init__()
        self.d_enc = d_enc
        self.d_proj = d_proj
        self.d_llm = d_llm
        self.downsample_rate = downsample_rate

        self.conv = nn.Conv1d(
            in_channels=d_enc,
            out_channels=d_proj,
            kernel_size=downsample_rate,
            stride=downsample_rate,
            padding=0,
        )
        self.net = nn.Sequential(
            nn.GELU(),
            nn.LayerNorm(d_proj),
            nn.Linear(d_proj, d_llm),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        return None

    def forward_chunk(
        self,
        h_chunk: torch.Tensor,          # [B, L_c, d_enc]
        llm_fb: Optional[torch.Tensor], # unused
        state,                          # unused
        chunk_lens: Optional[torch.Tensor] = None,
        is_final: bool = False,
        emit_threshold: float = 0.5,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], None, Dict]:
        B, L_c, _ = h_chunk.shape
        emitted_list: List[torch.Tensor] = []
        wait_steps: List[int] = []
        group_sizes: List[int] = []

        for b in range(B):
            cur_len = int(chunk_lens[b].item()) if chunk_lens is not None else L_c
            x_b = h_chunk[b, :cur_len, :]
            if cur_len == 0:
                emitted_list.append(h_chunk.new_zeros((0, self.d_llm)))
                continue

            rem = cur_len % self.downsample_rate
            if rem != 0:
                x_b = F.pad(x_b, (0, 0, 0, self.downsample_rate - rem))

            x_conv = self.conv(x_b.unsqueeze(0).transpose(1, 2)).transpose(1, 2).squeeze(0)
            z_b = self.net(x_conv)
            emitted_list.append(z_b)
            # 固定 r-x 卷积在 2x 步长 (120ms) 尺度下的等效等待步数 = r/2 - 1 (r=4 -> 1.0=120ms, r=5 -> 1.5=180ms)
            fixed_wait = max(0.0, self.downsample_rate / 2.0 - 1.0)
            fixed_grp = max(1, (self.downsample_rate + 1) // 2)
            for _ in range(z_b.size(0)):
                wait_steps.append(fixed_wait)
                group_sizes.append(fixed_grp)

        stats = {"wait_steps": wait_steps, "group_sizes": group_sizes}
        return emitted_list, None, None, stats


class StatefulCausalConv2x(nn.Module):
    """
    严格逐点等价于整句因果卷积的 2x 流式卷积层 (kernel_size=4, stride=2)。

    数学约定：
    - 整句输入 X (长度 T) 左侧补 K - stride = 2 帧零；若 T 为奇数则在句末补 1 帧零。
    - 输出总长度恒为 ceil(T / 2)，第 m 个输出覆盖 [2m-2, 2m-1, 2m, 2m+1]（严格因果，无未来帧泄露）。
    - 流式分块推理时，跨块维护长度恒为 2 或 3（<= K-1 = 3）的历史帧缓冲 buf，
      自动保持全局步幅相位；对任意奇偶长度切块，输出个数、数值、时间戳均与整句卷积逐点一致。
    """

    def __init__(self, d_enc: int, d_proj: int):
        super().__init__()
        self.kernel_size = 4
        self.stride = 2
        self.left_pad = self.kernel_size - self.stride  # 2
        self.conv = nn.Conv1d(
            in_channels=d_enc,
            out_channels=d_proj,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=0,
        )
        self.act_norm = nn.Sequential(
            nn.GELU(),
            nn.LayerNorm(d_proj),
        )

    def init_buf(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, int]:
        # (buf: [2, d_enc], consumed_input_frames: int)
        buf = torch.zeros((self.left_pad, self.conv.in_channels), device=device, dtype=dtype)
        return buf, 0

    def forward_full(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
        """整句参考前向，用于单元测试逐点比对"""
        T = x.size(0)
        if T == 0:
            return x.new_zeros((0, self.conv.out_channels)), []
        pad_left = x.new_zeros((self.left_pad, x.size(1)))
        pieces = [pad_left, x]
        if T % 2 == 1:
            pieces.append(x.new_zeros((1, x.size(1))))
        x_pad = torch.cat(pieces, dim=0)  # [T + 2 (+1), d_enc]
        y = self.conv(x_pad.unsqueeze(0).transpose(1, 2)).transpose(1, 2).squeeze(0)
        y = self.act_norm(y)
        # 每个输出对应的最后真实输入帧时间戳
        timestamps = [min(2 * m + 1, T - 1) for m in range(y.size(0))]
        return y, timestamps

    def forward_chunk_single(
        self,
        h_chunk: torch.Tensor,          # [L_c, d_enc]
        conv_state: Tuple[torch.Tensor, int],
        is_final: bool = False,
        flush_chunk: bool = False,
    ) -> Tuple[torch.Tensor, List[int], Tuple[torch.Tensor, int]]:
        buf, total_seen = conv_state
        L_c = h_chunk.size(0)
        new_total_seen = total_seen + L_c

        if L_c > 0:
            cat = torch.cat([buf, h_chunk], dim=0)
        else:
            cat = buf

        # 计算当前不补零可产出的完整 stride-2 窗口数
        L_cat = cat.size(0)
        outs: List[torch.Tensor] = []
        timestamps: List[int] = []

        if L_cat >= self.kernel_size:
            n_out = (L_cat - self.kernel_size) // self.stride + 1
            valid_len = self.kernel_size + (n_out - 1) * self.stride
            y_main = self.conv(cat[:valid_len].unsqueeze(0).transpose(1, 2)).transpose(1, 2).squeeze(0)
            y_main = self.act_norm(y_main)
            outs.append(y_main)

            # 第一个窗口右端对应的全局输入帧索引：
            # cat[0] 对应全局索引 (new_total_seen - L_cat)
            start_global = new_total_seen - L_cat
            for m in range(n_out):
                end_idx = start_global + m * self.stride + self.kernel_size - 1
                timestamps.append(end_idx)

            new_buf = cat[n_out * self.stride :]
        else:
            new_buf = cat

        # 若为句末（或启用块末零扣帧 flush_chunk）且还残留 1 个未消耗的奇数尾帧（此时 len(new_buf) == 3），
        # 右补 1 帧零立即吐出最后一步，并保留末尾 2 帧真实历史给下一块当跨块因果上下文
        if (is_final or flush_chunk) and new_total_seen > 0 and new_buf.size(0) == (self.kernel_size - 1):
            tail_win = torch.cat([new_buf, new_buf.new_zeros((1, new_buf.size(1)))], dim=0)
            y_tail = self.conv(tail_win.unsqueeze(0).transpose(1, 2)).transpose(1, 2).squeeze(0)
            y_tail = self.act_norm(y_tail)
            outs.append(y_tail)
            timestamps.append(new_total_seen - 1)
            new_buf = new_buf[1:]  # 保持长度为 2（末尾 2 帧真实历史）

        if len(outs) > 0:
            y_all = torch.cat(outs, dim=0)
        else:
            y_all = h_chunk.new_zeros((0, self.conv.out_channels))

        return y_all, timestamps, (new_buf, new_total_seen)


class StatefulMergeProjector(nn.Module):
    """
    v4 统一消融与主方法中间层（共享同一个 StatefulCausalConv2x 底座）：
    - mode == 'stateful_fixed_merge' (Config B): 2x 有状态卷积 + 固定 2 步合并（验证卷积底座）
    - mode == 'open_merge'           (Config C): 2x 有状态卷积 + 纯声学动态合并（每组 1..4 步，无丢帧）
    - mode == 'closed_loop_merge'    (Config D): Config C + 历史已提交 LLM 隐状态 FiLM 调制
    """

    def __init__(
        self,
        d_enc: int,
        d_proj: int,
        d_llm: int,
        dynamic_merge: bool = True,
        use_llm_feedback: bool = True,
        use_film: bool = True,
        max_group_size: int = 4,
        fixed_group_size: int = 2,
        fixed_match_stride: int = 4,
        reset_conv_history: bool = False,
        init_emit_rate_2x: float = 0.56,
        feedback_dropout: float = 0.15,
        feedback_noise_std: float = 0.02,
    ):
        super().__init__()
        self.d_enc = d_enc
        self.d_proj = d_proj
        self.d_llm = d_llm
        self.dynamic_merge = dynamic_merge
        self.use_llm_feedback = use_llm_feedback and dynamic_merge
        self.use_film = use_film and self.use_llm_feedback
        self.max_group_size = max_group_size
        self.fixed_group_size = fixed_group_size
        self.fixed_match_stride = fixed_match_stride
        self.reset_conv_history = reset_conv_history
        self.feedback_dropout = feedback_dropout
        self.feedback_noise_std = feedback_noise_std

        # 1. 严格逐点等价的 2x 有状态因果卷积
        self.causal_conv = StatefulCausalConv2x(d_enc, d_proj)

        # 2. LLM 历史已提交语义反馈投影 + 可选 FiLM 声学调制
        if self.use_llm_feedback:
            self.fb_proj = nn.Sequential(
                nn.LayerNorm(d_llm),
                nn.Linear(d_llm, d_proj),
                nn.SiLU(),
            )
            if self.use_film:
                self.film_gamma = nn.Linear(d_proj, d_proj)
                self.film_beta = nn.Linear(d_proj, d_proj)
                nn.init.zeros_(self.film_gamma.weight)
                nn.init.zeros_(self.film_gamma.bias)
                nn.init.zeros_(self.film_beta.weight)
                nn.init.zeros_(self.film_beta.bias)

        # 3. 动态分组打分器（每步决定“在此处结束当前组并发射 token”还是“继续合并，最多 4 步”）
        if self.dynamic_merge:
            self.len_emb = nn.Embedding(max_group_size + 1, 32)
            scorer_in = d_proj + 32 + (d_proj if self.use_llm_feedback else 0)
            self.scorer_fc1 = nn.Linear(scorer_in, d_proj // 2)
            self.scorer_fc2 = nn.Linear(d_proj // 2, 1)
            # 零偏置初始化使初始 p≈0.5（截断 G_max=4 几何分布期望组长≈1.875，初始帧率≈0.27，自然贴近 Config A 的 0.2797）
            nn.init.zeros_(self.scorer_fc2.bias)

        # 3.5. 独立内容注意力池化 + 组内保序位置门控（与 emit_logits 彻底解耦，防止 logit_0 < 0 抹除早帧）
        self.pos_scale = nn.Parameter(torch.zeros(max_group_size, d_proj))
        self.pos_bias = nn.Parameter(torch.zeros(max_group_size, d_proj))
        self.pool_score = nn.Linear(d_proj, 1)
        nn.init.zeros_(self.pool_score.weight)
        nn.init.zeros_(self.pool_score.bias)

        # 4. 映射到 LLM 词嵌入空间（对齐 Qwen 嵌入初始尺度 std=0.02）
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_proj),
            nn.Linear(d_proj, d_llm),
        )
        nn.init.normal_(self.out_proj[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj[-1].bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> List[Dict]:
        states = []
        for _ in range(batch_size):
            states.append(
                {
                    "conv_state": self.causal_conv.init_buf(device, dtype),
                    "grp_feats": [],    # List[Tensor[d_proj]] 未发射的当前组状态 (len < max_group_size)
                    "grp_logits": [],   # List[Tensor[]]       组内打分器 logits
                }
            )
        return states

    def _emit_group(
        self,
        grp_feats: List[torch.Tensor],
        grp_logits: List[torch.Tensor],
        trigger_prob: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        将当前组 (1..4 个 2x 声学状态) 保序聚合成 1 个连续声学 token：
        - 组内先做相对位置门控调制 (1 + pos_scale[i]) * u_i + pos_bias[i]，打破置换不变性、保留先后时序；
        - 使用独立于 emit_logits 的内容注意力头 pool_score 做 softmax 池化（彻底避免非发射步 logit_0 < 0 抹除早帧）；
        - 乘以 Straight-Through 门控因子 `1 + (p - p.detach())`（将 ASR 梯度直接传回 emit scorer）。
        """
        k = len(grp_feats)
        stacked = torch.stack(grp_feats, dim=0)  # [k, d_proj]
        pos_s = self.pos_scale[:k].to(dtype=stacked.dtype)
        pos_b = self.pos_bias[:k].to(dtype=stacked.dtype)
        pos_modulated = stacked * (1.0 + pos_s) + pos_b  # [k, d_proj]

        if k > 1:
            pool_logits = self.pool_score(pos_modulated).squeeze(-1)  # [k]
            weights = F.softmax(pool_logits, dim=0).unsqueeze(-1)     # [k, 1]
            merged = (pos_modulated * weights).sum(dim=0)
        else:
            merged = pos_modulated.squeeze(0)

        if trigger_prob is not None:
            # Straight-Through: 前向值严格为 1.0，反向把 ASR 梯度直接传回 trigger_prob (scorer)
            st_scale = 1.0 + (trigger_prob - trigger_prob.detach())
            merged = merged * st_scale
        return merged

    def forward_chunk(
        self,
        h_chunk: torch.Tensor,          # [B, L_c, d_enc]
        llm_fb: Optional[torch.Tensor], # [B, d_llm] 仅读取历史已提交 LLM 隐藏态
        state: List[Dict],
        chunk_lens: Optional[torch.Tensor] = None,
        is_final: bool = False,
        emit_threshold: float = 0.5,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], List[Dict], Dict]:
        B, L_c, _ = h_chunk.shape
        device = h_chunk.device

        # 预处理 LLM 历史语义反馈（仅 Config D）
        fb_proj_batch = None
        if self.use_llm_feedback:
            if llm_fb is None:
                llm_fb = h_chunk.new_zeros((B, self.d_llm))
            if self.training:
                if self.feedback_dropout > 0:
                    keep = (
                        torch.rand((B, 1), device=device, dtype=llm_fb.dtype)
                        >= self.feedback_dropout
                    ).to(llm_fb.dtype)
                    llm_fb = llm_fb * keep
                if self.feedback_noise_std > 0:
                    llm_fb = llm_fb + torch.randn_like(llm_fb) * self.feedback_noise_std
            fb_proj_batch = self.fb_proj(llm_fb)  # [B, d_proj]

        emitted_list: List[torch.Tensor] = []
        all_st_emits: List[torch.Tensor] = []
        wait_steps: List[int] = []
        group_sizes: List[int] = []
        new_states: List[Dict] = []

        for b in range(B):
            cur_len = int(chunk_lens[b].item()) if chunk_lens is not None else L_c
            x_b = h_chunk[b, :cur_len, :]
            st_b = state[b]

            # Step 1: 2x 有状态因果卷积（跨块保留末尾 2 帧真实左上下文，或消融模式下每块清零历史）
            cur_conv_state = (
                self.causal_conv.init_buf(device, h_chunk.dtype)
                if self.reset_conv_history
                else st_b["conv_state"]
            )
            u_seq, _, new_conv_state = self.causal_conv.forward_chunk_single(
                x_b, cur_conv_state, is_final=is_final, flush_chunk=True
            )

            # Step 2: 可选 FiLM 语义反馈调制（closed_loop_scorer_only 跳过 FiLM，仅将 fb_b 传入打分器）
            if self.use_llm_feedback and u_seq.size(0) > 0:
                fb_b = fb_proj_batch[b]  # [d_proj]
                if self.use_film:
                    gamma = self.film_gamma(fb_b).unsqueeze(0)  # [1, d_proj]
                    beta = self.film_beta(fb_b).unsqueeze(0)    # [1, d_proj]
                    u_mod = u_seq * (1.0 + gamma) + beta
                else:
                    u_mod = u_seq
            else:
                fb_b = None
                u_mod = u_seq

            # Step 3: 块内动态 1..4 步归组 + 块末零扣帧吐出（确保当前块全部声学证据在预测 Text_c 前送达 LLM）
            grp_feats: List[torch.Tensor] = list(st_b["grp_feats"])
            grp_logits: List[torch.Tensor] = list(st_b["grp_logits"])
            tokens_b: List[torch.Tensor] = []

            M = u_mod.size(0)
            if not self.dynamic_merge and M > 0:
                # Config B: 与 A_fixed (downsample_rate=fixed_match_stride) 逐块严格对齐 Token 数，
                # 将 M 个 2x 卷积状态按块长尽量均分（例: 10 帧 -> M=5, A5发2个 -> 固定切 [3, 2]；6 帧 -> M=3, A5发2个 -> [2, 1]）
                k_target = min(M, max(1, (cur_len + self.fixed_match_stride - 1) // self.fixed_match_stride))
                base, rem = divmod(M, k_target)
                plan = [base + 1] * rem + [base] * (k_target - rem)
                offset = 0
                for g_sz in plan:
                    g_feats = [u_mod[offset + idx] for idx in range(g_sz)]
                    offset += g_sz
                    tokens_b.append(self._emit_group(g_feats, [], None))
                    wait_steps.append(g_sz - 1)
                    group_sizes.append(g_sz)
                grp_feats = []
            else:
                for t in range(M):
                    u_t = u_mod[t]
                    is_chunk_end = (t == M - 1)
                    cur_grp_len = len(grp_feats) + 1  # 加入 u_t 后的组长度 in [1..max_group_size]

                    # Config C / D: 块内动态 1..4 步合并 + 块末零扣帧
                    len_idx = torch.tensor(
                        min(cur_grp_len, self.max_group_size), dtype=torch.long, device=device
                    )
                    len_vec = self.len_emb(len_idx)
                    if self.use_llm_feedback:
                        s_in = torch.cat([u_t, len_vec, fb_b], dim=-1)
                    else:
                        s_in = torch.cat([u_t, len_vec], dim=-1)

                    logit_t = self.scorer_fc2(F.gelu(self.scorer_fc1(s_in))).squeeze(-1)
                    prob_t = torch.sigmoid(logit_t)

                    grp_feats.append(u_t)
                    grp_logits.append(logit_t)

                    # 硬门控触发条件：打分器 >= emit_threshold 或 达到最大等待上限 (4 步) 或 块末强制吐出（0ms 扣帧）
                    should_emit = (
                        (float(prob_t.item()) >= emit_threshold)
                        or (cur_grp_len >= self.max_group_size)
                        or is_chunk_end
                    )
                    # Straight-Through 实际发射指示器：前向值严格等于真实二值发射 (0/1)，反向梯度传给 prob_t
                    hard_val = 1.0 if should_emit else 0.0
                    st_emit_t = (hard_val - prob_t.detach()) + prob_t
                    all_st_emits.append(st_emit_t)

                    if should_emit:
                        k = len(grp_feats)
                        tokens_b.append(self._emit_group(grp_feats, grp_logits, prob_t))
                        wait_steps.append(k - 1)
                        group_sizes.append(k)
                        grp_feats = []
                        grp_logits = []

            # 若整个句子的最后一个 chunk 刚好没有任何新 2x 输出但缓冲区还剩未吐出的旧状态，句末强制吐出
            if is_final and len(grp_feats) > 0:
                k = len(grp_feats)
                last_prob = torch.sigmoid(grp_logits[-1]) if len(grp_logits) > 0 else None
                tokens_b.append(self._emit_group(grp_feats, grp_logits, last_prob))
                wait_steps.append(k - 1)
                group_sizes.append(k)
                grp_feats = []
                grp_logits = []

            if len(tokens_b) > 0:
                z_b = self.out_proj(torch.stack(tokens_b, dim=0))  # [K_b, d_llm]
            else:
                z_b = h_chunk.new_zeros((0, self.d_llm))
            emitted_list.append(z_b)

            new_states.append(
                {
                    "conv_state": new_conv_state,
                    "grp_feats": grp_feats,
                    "grp_logits": grp_logits,
                }
            )

        st_emits_tensor = torch.stack(all_st_emits, dim=0) if len(all_st_emits) > 0 else None
        stats = {"wait_steps": wait_steps, "group_sizes": group_sizes}
        return emitted_list, st_emits_tensor, new_states, stats


def build_projector(
    mode: str,
    d_enc: int,
    d_proj: int,
    d_llm: int,
    downsample_rate: int = 4,
    target_rate: float = 0.2797,
    feedback_dropout: float = 0.15,
) -> nn.Module:
    # 将原始帧级目标 token_rate (默认对齐 Config A 的 0.2797) 换算为 2x 卷积后的发射率 (≈ 0.5594)
    target_emit_2x = min(max(target_rate * 2.0, 0.25), 0.95)

    if mode == "fixed":
        return FixedStreamingProjector(
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=d_llm,
            downsample_rate=downsample_rate,
        )
    elif mode == "stateful_fixed_merge":
        return StatefulMergeProjector(
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=d_llm,
            dynamic_merge=False,
            use_llm_feedback=False,
            fixed_group_size=2,
            fixed_match_stride=downsample_rate,
            reset_conv_history=False,
        )
    elif mode == "stateful_fixed_merge_no_history":
        return StatefulMergeProjector(
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=d_llm,
            dynamic_merge=False,
            use_llm_feedback=False,
            fixed_group_size=2,
            fixed_match_stride=downsample_rate,
            reset_conv_history=True,
        )
    elif mode == "open_merge":
        return StatefulMergeProjector(
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=d_llm,
            dynamic_merge=True,
            use_llm_feedback=False,
            max_group_size=4,
            init_emit_rate_2x=target_emit_2x,
        )
    elif mode == "closed_loop_scorer_only":
        return StatefulMergeProjector(
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=d_llm,
            dynamic_merge=True,
            use_llm_feedback=True,
            use_film=False,
            max_group_size=4,
            init_emit_rate_2x=target_emit_2x,
            feedback_dropout=feedback_dropout,
        )
    elif mode == "closed_loop_merge":
        return StatefulMergeProjector(
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=d_llm,
            dynamic_merge=True,
            use_llm_feedback=True,
            use_film=True,
            max_group_size=4,
            init_emit_rate_2x=target_emit_2x,
            feedback_dropout=feedback_dropout,
        )
    else:
        raise ValueError(
            f"Unknown projector mode: {mode}. "
            "Choose from fixed / stateful_fixed_merge / open_merge / closed_loop_scorer_only / closed_loop_merge."
        )


def compute_budget_loss(
    st_emits_list: List[torch.Tensor],
    target_frame_rate: float = 0.2797,
) -> torch.Tensor:
    """
    基于 Straight-Through 实际发射指示器的预算约束：
    前向严格约束【真实硬门控发射率】而非连续概率均值（彻底消除“p=0.5594 却步步过 0.5 变 2x”的漏洞），
    反向梯度平滑回传给打分器 prob_t。
    """
    if len(st_emits_list) == 0:
        return torch.tensor(0.0)
    all_e = torch.cat([e.reshape(-1) for e in st_emits_list], dim=0)
    target_emit_2x = min(max(target_frame_rate * 2.0, 0.25), 0.95)
    return (all_e.mean() - target_emit_2x).pow(2)
