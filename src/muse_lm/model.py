from dataclasses import dataclass
from math import sqrt

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from muse_lm.config import MUSEConfig


@dataclass
class FuturePrediction:
    candidates: Tensor
    probabilities: Tensor


@dataclass
class MUSEOutput:
    logits: Tensor
    hidden_states: Tensor
    future_predictions: tuple[FuturePrediction, ...]
    draft_logits: tuple[Tensor, ...]
    loops_used: int
    routing_scores: tuple[Tensor, ...]
    recurrent_hidden_states: tuple[Tensor, ...]
    value_predictions: tuple[Tensor, ...]


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float) -> None:
        super().__init__()
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        positions = torch.arange(query.size(-2), device=query.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(positions, self.inv_freq)
        cos = angles.cos().to(query.dtype)[None, None]
        sin = angles.sin().to(query.dtype)[None, None]
        return self._rotate(query, cos, sin), self._rotate(key, cos, sin)

    @staticmethod
    def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        kv_dim = config.n_kv_heads * config.head_dim
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim) if config.qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(config.head_dim) if config.qk_norm else nn.Identity()
        self.gate = nn.Linear(config.d_model, config.n_heads, bias=False) if config.head_gate else None
        self.rope = RotaryEmbedding(config.head_dim, config.rope_base)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        query = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        query, key = self.rope(self.q_norm(query), self.k_norm(key))
        repeats = self.n_heads // self.n_kv_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        if self.gate is not None:
            output = output * self.gate(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.o_proj(output)


class SwiGLU(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = nn.RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)
        self.dropout = config.dropout

    def forward(self, x: Tensor) -> Tensor:
        x = x + F.dropout(self.attn(self.attn_norm(x)), self.dropout, self.training)
        return x + F.dropout(self.ffn(self.ffn_norm(x)), self.dropout, self.training)


class FuturePredictor(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.shared = nn.Linear(config.d_model, config.future_rank, bias=False)
        self.branches = nn.Parameter(
            torch.empty(config.future_hypotheses, config.future_rank, config.d_model)
        )
        self.router = nn.Linear(config.d_model, config.future_hypotheses, bias=False)

    def forward(self, hidden_states: Tensor) -> FuturePrediction:
        latent = F.silu(self.shared(hidden_states))
        candidates = torch.einsum("btr,krd->btkd", latent, self.branches)
        return FuturePrediction(
            candidates=F.normalize(candidates, dim=-1),
            probabilities=self.router(hidden_states).softmax(dim=-1),
        )


class LowRankDraftHead(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.down = nn.Linear(config.d_model, config.draft_rank, bias=False)
        self.up = nn.Linear(config.draft_rank, config.vocab_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.up(F.silu(self.down(hidden_states)))


class ValueHead(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.linear = nn.Linear(config.d_model, 1)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.linear(hidden_states).squeeze(-1)


class MUSEModel(nn.Module):
    def __init__(self, config: MUSEConfig) -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing = False
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.entry_blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_entry_layers))
        self.recurrent_blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_recurrent_layers)
        )
        self.exit_blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_exit_layers))
        self.future_predictor = FuturePredictor(config)
        self.draft_head = LowRankDraftHead(config)
        self.value_head = ValueHead(config)
        self.final_norm = nn.RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_module)
        nn.init.normal_(self.future_predictor.branches, std=config.init_std)
        residual_std = config.init_std / sqrt(2 * config.max_effective_layers)
        for block in (*self.entry_blocks, *self.recurrent_blocks, *self.exit_blocks):
            nn.init.normal_(block.attn.o_proj.weight, std=residual_std)
            nn.init.normal_(block.ffn.down_proj.weight, std=residual_std)

    def _init_module(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.init_std)

    def enable_activation_checkpointing(self, enabled: bool = True) -> None:
        self.activation_checkpointing = enabled

    def _run_block(self, block: TransformerBlock, hidden_states: Tensor) -> Tensor:
        if self.activation_checkpointing and self.training:
            return checkpoint(block, hidden_states, use_reentrant=False)
        return block(hidden_states)

    def _validate_input(self, input_ids: Tensor) -> None:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")

    def _enter(self, input_ids: Tensor) -> Tensor:
        hidden_states = self.token_embedding(input_ids)
        for block in self.entry_blocks:
            hidden_states = self._run_block(block, hidden_states)
        return hidden_states

    def _recur(self, hidden_states: Tensor) -> Tensor:
        for block in self.recurrent_blocks:
            hidden_states = self._run_block(block, hidden_states)
        return hidden_states

    def _finish(
        self,
        hidden_states: Tensor,
        predictions: list[FuturePrediction],
        draft_logits: list[Tensor],
        routing_scores: list[Tensor],
        recurrent_hidden_states: list[Tensor],
        value_predictions: list[Tensor],
    ) -> MUSEOutput:
        for block in self.exit_blocks:
            hidden_states = self._run_block(block, hidden_states)
        hidden_states = self.final_norm(hidden_states)
        return MUSEOutput(
            logits=self.lm_head(hidden_states),
            hidden_states=hidden_states,
            future_predictions=tuple(predictions),
            draft_logits=tuple(draft_logits),
            loops_used=len(predictions),
            routing_scores=tuple(routing_scores),
            recurrent_hidden_states=tuple(recurrent_hidden_states),
            value_predictions=tuple(value_predictions),
        )

    def forward(self, input_ids: Tensor, loops: int = 1) -> MUSEOutput:
        self._validate_input(input_ids)
        if not 1 <= loops <= self.config.max_loops:
            raise ValueError("loops must be between 1 and max_loops")
        hidden_states = self._enter(input_ids)
        predictions = []
        draft_logits = []
        recurrent_hidden_states = []
        value_predictions = []
        for _ in range(loops):
            hidden_states = self._recur(hidden_states)
            predictions.append(self.future_predictor(hidden_states))
            draft_logits.append(self.draft_head(hidden_states))
            recurrent_hidden_states.append(hidden_states)
            value_predictions.append(self.value_head(hidden_states))
        return self._finish(hidden_states, predictions, draft_logits, [], recurrent_hidden_states, value_predictions)

    def forward_adaptive(
        self,
        input_ids: Tensor,
        min_loops: int = 2,
        max_loops: int | None = None,
        threshold: float = 0.01,
    ) -> MUSEOutput:
        self._validate_input(input_ids)
        max_loops = self.config.max_loops if max_loops is None else max_loops
        if not 2 <= min_loops <= max_loops <= self.config.max_loops:
            raise ValueError("adaptive loop limits must satisfy 2 <= min <= max <= config.max_loops")
        hidden_states = self._enter(input_ids)
        predictions = []
        draft_logits = []
        routing_scores = []
        recurrent_hidden_states = []
        value_predictions = []
        for loop in range(1, max_loops + 1):
            hidden_states = self._recur(hidden_states)
            predictions.append(self.future_predictor(hidden_states))
            draft_logits.append(self.draft_head(hidden_states))
            recurrent_hidden_states.append(hidden_states)
            value = self.value_head(hidden_states)
            value_predictions.append(value)
            if loop >= min_loops:
                last_value = value[:, -1]
                routing_scores.append(last_value)
                if torch.all(last_value.detach() <= threshold):
                    break
        return self._finish(hidden_states, predictions, draft_logits, routing_scores, recurrent_hidden_states, value_predictions)

    def num_parameters(self, trainable_only: bool = True) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (parameter for parameter in parameters if parameter.requires_grad)
        return sum(parameter.numel() for parameter in parameters)
