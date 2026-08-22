from dataclasses import dataclass


@dataclass(frozen=True)
class MUSEConfig:
    vocab_size: int = 8192
    d_model: int = 672
    n_heads: int = 12
    n_kv_heads: int = 3
    d_ff: int = 1792
    n_entry_layers: int = 3
    n_recurrent_layers: int = 3
    n_exit_layers: int = 3
    max_loops: int = 4
    max_seq_len: int = 512
    future_hypotheses: int = 4
    future_rank: int = 128
    draft_rank: int = 64
    rope_base: float = 10_000.0
    dropout: float = 0.0
    qk_norm: bool = True
    head_gate: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.d_model <= 0 or self.d_ff <= 0:
            raise ValueError("model dimensions must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if min(self.n_entry_layers, self.n_recurrent_layers, self.n_exit_layers) <= 0:
            raise ValueError("every layer group must be non-empty")
        if self.max_loops <= 0 or self.max_seq_len <= 0:
            raise ValueError("max_loops and max_seq_len must be positive")
        if self.future_hypotheses <= 0 or self.future_rank <= 0 or self.draft_rank <= 0:
            raise ValueError("auxiliary prediction dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_unique_layers(self) -> int:
        return self.n_entry_layers + self.n_recurrent_layers + self.n_exit_layers

    @property
    def max_effective_layers(self) -> int:
        return self.n_entry_layers + self.max_loops * self.n_recurrent_layers + self.n_exit_layers

    @classmethod
    def proxy(cls) -> "MUSEConfig":
        return cls(
            vocab_size=4096,
            d_model=320,
            n_heads=10,
            n_kv_heads=2,
            d_ff=896,
            future_rank=64,
        )

    @classmethod
    def tiny(cls) -> "MUSEConfig":
        return cls(
            vocab_size=300,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_entry_layers=1,
            n_recurrent_layers=1,
            n_exit_layers=1,
            max_loops=3,
            max_seq_len=64,
            future_hypotheses=3,
            future_rank=16,
            draft_rank=16,
        )
