"""Smoke test do ambiente local (Python, PyTorch, CUDA e GPU)."""

from __future__ import annotations

import platform
import sys

import numpy as np
import torch


def main() -> None:
    print("=== llama-khaos-0.1-br | Verificação de Ambiente ===")
    print(f"Python:  {sys.version.split()[0]} ({sys.executable})")
    print(f"Sistema: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"NumPy:   {np.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA disponível: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("AVISO: CUDA não está disponível. O treino em GPU não poderá usar CUDA.")
        return

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU:     {props.name} ({vram_gb:.2f} GiB VRAM)")
    print(f"Arch:    sm_{props.major}{props.minor}")
    print(f"CUDA rt: {torch.version.cuda}")
    print(f"bf16 ok: {torch.cuda.is_bf16_supported()}")

    # Teste rápido de multiplicação de matrizes em bf16 na GPU
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    print(f"Smoke test bf16 matmul: OK (shape={tuple(y.shape)}, dtype={y.dtype})")


if __name__ == "__main__":
    main()
