from typing import Dict, List, Optional
import torch
import torch.nn as nn
from projectors import build_projector, compute_budget_loss


class StreamingSpeechLLM(nn.Module):
    """
    v4 流式交错 Speech-LLM 统一封装，支持 4 组严格对照配置：
      - A: fixed                 (原版无状态 4x 卷积基线)
      - B: stateful_fixed_merge  (2x 逐点等价有状态卷积 + 固定 2 步合并)
      - C: open_merge            (2x 逐点等价有状态卷积 + 纯声学动态 1..4 步合并)
      - D: closed_loop_merge     (C + 历史已提交 LLM 隐藏态 FiLM 闭环反馈)
    """

    def __init__(
        self,
        llm: nn.Module,
        d_enc: int,
        d_proj: int,
        eoc_token_id: int,
        eos_token_id: int,
        pad_token_id: int,
        projector_mode: str = "closed_loop_merge",
        downsample_rate: int = 4,
        target_rate: float = 0.2797,
        budget_lambda: float = 10.0,
        feedback_dropout: float = 0.15,
    ):
        super().__init__()
        self.llm = llm
        self.d_llm = llm.config.hidden_size
        self.eoc_token_id = eoc_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.projector_mode = projector_mode
        self.target_rate = target_rate
        self.budget_lambda = budget_lambda

        self.projector = build_projector(
            mode=projector_mode,
            d_enc=d_enc,
            d_proj=d_proj,
            d_llm=self.d_llm,
            downsample_rate=downsample_rate,
            target_rate=target_rate,
            feedback_dropout=feedback_dropout,
        )

    def _get_input_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.llm.get_input_embeddings()(token_ids)

    @torch.no_grad()
    def _precompute_text_hidden_table(
        self,
        prompt_ids: torch.Tensor,                     # [L_p]
        text_chunks_batch: List[List[torch.Tensor]],  # B x C_b, each [L_txt]
        device: torch.device,
    ) -> torch.Tensor:
        """
        一次性并行计算每个样本完整文本前缀 [Prompt, Y_0, Y_1, ..., Y_{C-1}] 的 LLM 末层隐状态表，
        供训练循环按“真实提交时刻（含零发射块顺延）” O(1) 索引读取历史已提交状态。
        """
        B = len(text_chunks_batch)
        full_seqs: List[torch.Tensor] = []
        for b in range(B):
            pieces = [prompt_ids.to(device)]
            for y_c in text_chunks_batch[b]:
                y_c = y_c.to(device)
                if y_c.numel() > 0:
                    pieces.append(y_c)
            full_seqs.append(torch.cat(pieces, dim=0))

        max_len = max(s.numel() for s in full_seqs)
        padded_ids = torch.full((B, max_len), self.pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for b, s in enumerate(full_seqs):
            padded_ids[b, : s.numel()] = s
            attn_mask[b, : s.numel()] = 1

        outputs = self.llm(
            input_ids=padded_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        return outputs.hidden_states[-1].detach()  # [B, max_len, d_llm]

    def forward(
        self,
        prompt_ids: torch.Tensor,                        # [L_p]
        encoder_chunks_batch: List[List[torch.Tensor]],  # B x C_b, each [L_c, d_enc]
        text_chunks_batch: List[List[torch.Tensor]],     # B x C_b, each [L_y]
        emit_threshold: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        device = next(self.projector.parameters()).device
        proj_dtype = next(self.projector.parameters()).dtype
        B = len(encoder_chunks_batch)
        prompt_len = prompt_ids.numel()

        use_fb = self.projector_mode in ("closed_loop_scorer_only", "closed_loop_merge")
        if use_fb:
            hidden_table = self._precompute_text_hidden_table(prompt_ids, text_chunks_batch, device)
        else:
            hidden_table = None

        prompt_emb = self._get_input_embeddings(prompt_ids.to(device))
        eoc_emb = self._get_input_embeddings(
            torch.tensor([self.eoc_token_id], dtype=torch.long, device=device)
        )
        eos_emb = self._get_input_embeddings(
            torch.tensor([self.eos_token_id], dtype=torch.long, device=device)
        )

        interleaved_embs: List[torch.Tensor] = []
        interleaved_labels: List[torch.Tensor] = []
        all_st_emits: List[torch.Tensor] = []
        total_acoustic_frames = 0
        total_emitted_tokens = 0
        total_chunks = 0
        zero_emit_chunks = 0

        for b in range(B):
            state = self.projector.init_state(1, device=device, dtype=proj_dtype)
            emb_parts = [prompt_emb]
            label_parts = [torch.full((prompt_emb.size(0),), -100, dtype=torch.long, device=device)]

            # 严格与推理一致：若某块零发射，待监督文本顺延到下一次实际发射，且历史反馈保持不变
            pending_text_parts: List[torch.Tensor] = []
            committed_text_cnt = 0
            cur_llm_fb = torch.zeros((1, self.d_llm), device=device, dtype=proj_dtype)

            num_chunks = len(encoder_chunks_batch[b])
            for c in range(num_chunks):
                h_c = encoder_chunks_batch[b][c].to(device=device, dtype=proj_dtype)
                total_acoustic_frames += h_c.size(0)
                total_chunks += 1
                is_final = (c == num_chunks - 1)

                emitted_list, st_emits_c, state, _ = self.projector.forward_chunk(
                    h_c.unsqueeze(0),
                    llm_fb=cur_llm_fb if use_fb else None,
                    state=state,
                    is_final=is_final,
                    emit_threshold=emit_threshold,
                )
                z_c = emitted_list[0].to(dtype=prompt_emb.dtype)
                total_emitted_tokens += z_c.size(0)

                if st_emits_c is not None:
                    all_st_emits.append(st_emits_c)

                y_c = text_chunks_batch[b][c].to(device=device, dtype=torch.long)
                if y_c.numel() > 0:
                    pending_text_parts.append(y_c)

                # 零发射非末块：与推理行为严格对齐 —— 不进 LLM、文本顺延、不提前更新反馈！
                if z_c.size(0) == 0 and not is_final:
                    zero_emit_chunks += 1
                    continue

                if z_c.size(0) > 0:
                    emb_parts.append(z_c)
                    label_parts.append(
                        torch.full((z_c.size(0),), -100, dtype=torch.long, device=device)
                    )

                if len(pending_text_parts) > 0:
                    y_flush = torch.cat(pending_text_parts, dim=0)
                    emb_parts.append(self._get_input_embeddings(y_flush))
                    label_parts.append(y_flush)
                    committed_text_cnt += y_flush.numel()
                    pending_text_parts = []
                    # 仅在真正提交新文本后更新历史语义反馈
                    if hidden_table is not None:
                        fb_pos = prompt_len + committed_text_cnt - 1
                        cur_llm_fb = hidden_table[b, fb_pos, :].to(dtype=proj_dtype).unsqueeze(0)

                end_id = self.eos_token_id if is_final else self.eoc_token_id
                end_emb = eos_emb if is_final else eoc_emb
                emb_parts.append(end_emb)
                label_parts.append(torch.tensor([end_id], dtype=torch.long, device=device))

            interleaved_embs.append(torch.cat(emb_parts, dim=0))
            interleaved_labels.append(torch.cat(label_parts, dim=0))

        max_seq_len = max(e.size(0) for e in interleaved_embs)
        inputs_embeds = torch.zeros(
            (B, max_seq_len, self.d_llm), dtype=prompt_emb.dtype, device=device
        )
        attention_mask = torch.zeros((B, max_seq_len), dtype=torch.long, device=device)
        labels = torch.full((B, max_seq_len), -100, dtype=torch.long, device=device)

        for b in range(B):
            L = interleaved_embs[b].size(0)
            inputs_embeds[b, :L, :] = interleaved_embs[b]
            attention_mask[b, :L] = 1
            labels[b, :L] = interleaved_labels[b]

        llm_out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        loss_asr = llm_out.loss

        if self.projector_mode in ("open_merge", "closed_loop_scorer_only", "closed_loop_merge") and len(all_st_emits) > 0:
            loss_budget = compute_budget_loss(all_st_emits, target_frame_rate=self.target_rate)
            loss = loss_asr + self.budget_lambda * loss_budget
        else:
            loss_budget = torch.tensor(0.0, device=device)
            loss = loss_asr

        return {
            "loss": loss,
            "loss_asr": loss_asr.detach(),
            "loss_budget": loss_budget.detach(),
            "token_rate": torch.tensor(
                total_emitted_tokens / max(total_acoustic_frames, 1), device=device
            ),
            "skip_rate": torch.tensor(
                zero_emit_chunks / max(total_chunks, 1), device=device
            ),
        }

    @torch.no_grad()
    def generate_streaming(
        self,
        prompt_ids: torch.Tensor,           # [L_p]
        encoder_chunks: List[torch.Tensor], # C chunks, each [L_c, d_enc]
        max_new_tokens_per_chunk: int = 8,
        emit_threshold: float = 0.5,
    ) -> Dict:
        """
        严格流式推理（带 KV Cache + 复用上一次已提交文本隐状态，绝不额外多跑一次 LLM）：
        - 首块用默认零状态；
        - 若某块未提交新文本，沿用旧的 llm_fb；
        - 记录每组 token 的合并等待步数 (wait_steps) 和实际发射 token 数。
        """
        self.eval()
        device = next(self.projector.parameters()).device
        proj_dtype = next(self.projector.parameters()).dtype

        prompt_emb = self._get_input_embeddings(prompt_ids.to(device)).unsqueeze(0)
        llm_dtype = prompt_emb.dtype

        out = self.llm(
            inputs_embeds=prompt_emb,
            use_cache=True,
            output_hidden_states=True,
        )
        past_key_values = out.past_key_values
        # 默认零状态：仅当有新文本被提交时才更新
        llm_fb = torch.zeros((1, self.d_llm), device=device, dtype=proj_dtype)
        state = self.projector.init_state(1, device=device, dtype=proj_dtype)

        all_generated_ids: List[int] = []
        chunk_generated_ids: List[List[int]] = []
        total_frames = 0
        total_emitted_tokens = 0
        zero_emit_chunks = 0
        wait_steps_all: List[int] = []
        group_sizes_all: List[int] = []

        num_chunks = len(encoder_chunks)
        for c, h_c in enumerate(encoder_chunks):
            h_c = h_c.to(device=device, dtype=proj_dtype)
            total_frames += h_c.size(0)
            is_final = (c == num_chunks - 1)

            use_fb = self.projector_mode in ("closed_loop_scorer_only", "closed_loop_merge")
            emitted_list, _, state, stats = self.projector.forward_chunk(
                h_c.unsqueeze(0),
                llm_fb=llm_fb if use_fb else None,
                state=state,
                is_final=is_final,
                emit_threshold=emit_threshold,
            )
            wait_steps_all.extend(stats["wait_steps"])
            group_sizes_all.extend(stats["group_sizes"])

            z_c = emitted_list[0].to(dtype=llm_dtype)
            total_emitted_tokens += z_c.size(0)

            if z_c.size(0) == 0:
                zero_emit_chunks += 1
                chunk_generated_ids.append([])
                # 未发射新声学 token，不调用 LLM，沿用旧 llm_fb
                continue

            out = self.llm(
                inputs_embeds=z_c.unsqueeze(0),
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
            )
            past_key_values = out.past_key_values
            next_token_logits = out.logits[:, -1, :]

            cur_chunk_ids: List[int] = []
            last_committed_hidden: Optional[torch.Tensor] = None
            hit_end = False

            for _ in range(max_new_tokens_per_chunk):
                next_id = int(torch.argmax(next_token_logits, dim=-1).item())
                if next_id in (self.eoc_token_id, self.eos_token_id):
                    end_emb = self._get_input_embeddings(
                        torch.tensor([[next_id]], dtype=torch.long, device=device)
                    )
                    out = self.llm(
                        inputs_embeds=end_emb,
                        past_key_values=past_key_values,
                        use_cache=True,
                        output_hidden_states=True,
                    )
                    past_key_values = out.past_key_values
                    hit_end = True
                    break

                if (
                    len(cur_chunk_ids) >= 2
                    and cur_chunk_ids[-1] == next_id
                    and cur_chunk_ids[-2] == next_id
                ):
                    break

                cur_chunk_ids.append(next_id)
                all_generated_ids.append(next_id)

                tok_emb = self._get_input_embeddings(
                    torch.tensor([[next_id]], dtype=torch.long, device=device)
                )
                out = self.llm(
                    inputs_embeds=tok_emb,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_key_values = out.past_key_values
                next_token_logits = out.logits[:, -1, :]
                # 仅记录真正已提交的文本 token 隐状态
                last_committed_hidden = out.hidden_states[-1][:, -1, :]

            if not hit_end:
                end_emb = self._get_input_embeddings(
                    torch.tensor([[self.eoc_token_id]], dtype=torch.long, device=device)
                )
                out = self.llm(
                    inputs_embeds=end_emb,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_key_values = out.past_key_values

            chunk_generated_ids.append(cur_chunk_ids)
            # 只有本块确实提交了新文本时才更新 llm_fb；否则严格沿用上一次已提交状态
            if last_committed_hidden is not None:
                llm_fb = last_committed_hidden.to(dtype=proj_dtype)

        return {
            "generated_ids": all_generated_ids,
            "chunk_generated_ids": chunk_generated_ids,
            "total_frames": total_frames,
            "total_emitted_tokens": total_emitted_tokens,
            "token_rate": total_emitted_tokens / max(total_frames, 1),
            "compression_ratio": total_frames / max(total_emitted_tokens, 1),
            "skipped_chunks": zero_emit_chunks,
            "num_chunks": num_chunks,
            "wait_steps": wait_steps_all,
            "group_sizes": group_sizes_all,
        }
