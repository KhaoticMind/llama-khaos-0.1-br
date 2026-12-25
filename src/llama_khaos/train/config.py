"""Configuração explícita e reprodutível do loop de pré-treinamento (Etapa 5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class PretrainConfig:
    """Hiperparâmetros do pré-treinamento do `llama-khaos-0.1-br`."""

    # Dados e saídas
    train_bin: Path = Path("data/shards/train.bin")
    val_bin: Path = Path("data/shards/val.bin")
    tokenizer_path: Path = Path("outputs/tokenizers/gigaverbo_00/tokenizer.json")
    output_dir: Path = Path("checkpoints/pretrain")

    # Janela de contexto e tamanho de lote efetivo
    # Lote efetivo = micro_batch_size × grad_accum_steps × seq_len
    # Padrão: 8 × 8 × 1.024 = 65.536 tokens por passo de otimizador
    seq_len: int = 1_024
    micro_batch_size: int = 8
    grad_accum_steps: int = 8

    # Otimizador AdamW + Warmup + Cosine Decay
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Duração do treino (ex.: ~30.500 steps × 65.536 tok ≈ 2,0B tokens Chinchilla)
    warmup_steps: int = 500
    max_steps: int = 30_500

    # Avaliação, logs e checkpoints
    log_interval: int = 10
    eval_interval: int = 250
    eval_batches: int = 20
    save_interval: int = 1_000
    sample_prompt: str = "A inteligência artificial no Brasil"

    # Hardware e reprodutibilidade
    seed: int = 42
    device: str = "cuda"
    use_bf16: bool = True
    compile_model: bool = False

    @property
    def tokens_per_step(self) -> int:
        """Total de tokens processados a cada atualização real de pesos."""
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def total_planned_tokens(self) -> int:
        """Total aproximado de tokens ao longo de `max_steps`."""
        return self.tokens_per_step * self.max_steps

    def to_dict(self) -> dict:
        data = asdict(self)
        for k, v in data.items():
            if isinstance(v, Path):
                data[k] = str(v)
        return data
