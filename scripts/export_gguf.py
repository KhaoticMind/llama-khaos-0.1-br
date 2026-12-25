"""CLI da Etapa 8: exporta checkpoint `.pt` -> Hugging Face -> GGUF (`llama.cpp`).

Por que um wrapper fino em vez de chamar `convert_hf_to_gguf.py` cru?
Porque o `llama.cpp` identifica o pré-tokenizador BPE (`tokenizer.ggml.pre`) por
um hash SHA-256 hardcoded dos modelos famosos do Hugging Face. Como treinamos um
**tokenizador BPE próprio em pt-BR** (usando `ByteLevel` padrão GPT-2), este script
informa `"gpt-2"` como fallback limpo sem precisar modificar o repositório do `llama.cpp`!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llama_khaos.export.to_hf import export_checkpoint_to_hf


def convert_hf_dir_to_gguf(
    hf_dir: Path,
    outfile: Path,
    llama_cpp_dir: Path,
    outtype: str = "f16",
    pre_tokenizer_name: str = "gpt-2",
) -> Path:
    """Converte um diretório Hugging Face (`LlamaForCausalLM`) em `.gguf` via `llama.cpp`."""
    if not (llama_cpp_dir / "convert_hf_to_gguf.py").exists():
        raise FileNotFoundError(
            f"convert_hf_to_gguf.py não encontrado em {llama_cpp_dir}. "
            "Passe o caminho correto com --llama-cpp-dir."
        )

    sys.path.insert(0, str(llama_cpp_dir))
    sys.path.insert(0, str(llama_cpp_dir / "gguf-py"))

    import gguf  # type: ignore[import-not-found]
    from conversion.llama import LlamaModel  # type: ignore[import-not-found]

    class KhaosLlamaModel(LlamaModel):
        """Usa o conversor oficial do llama.cpp com fallback para nosso BPE próprio em pt-BR."""

        model_arch = LlamaModel.model_arch

        def get_vocab_base_pre(self, tokenizer) -> str:
            try:
                return super().get_vocab_base_pre(tokenizer)
            except NotImplementedError:
                return pre_tokenizer_name

    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }
    if outtype not in ftype_map:
        raise ValueError(f"outtype inválido: {outtype}. Use {list(ftype_map)}.")

    outfile.parent.mkdir(parents=True, exist_ok=True)
    hparams = KhaosLlamaModel.load_hparams(hf_dir, is_mistral_format=False)
    model_instance = KhaosLlamaModel(
        dir_model=hf_dir,
        ftype=ftype_map[outtype],
        fname_out=outfile,
        is_big_endian=False,
        use_temp_file=False,
        eager=False,
        metadata_override=None,
        model_name="llama-khaos-0.1-br",
        split_max_tensors=0,
        split_max_size=0,
        dry_run=False,
        small_first_shard=False,
        hparams=hparams,
    )
    model_instance.write()
    return outfile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Converte checkpoint PyTorch do llama-khaos-0.1-br diretamente para GGUF."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint `.pt`.")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("outputs/tokenizers/gigaverbo_00/tokenizer.json"),
        help="Caminho para `tokenizer.json`.",
    )
    parser.add_argument(
        "--hf-dir",
        type=Path,
        default=Path("outputs/hf/llama-khaos-0.1-br"),
        help="Diretório intermediário Hugging Face.",
    )
    parser.add_argument(
        "--outfile",
        type=Path,
        default=Path("outputs/gguf/llama-khaos-0.1-br-f16.gguf"),
        help="Arquivo `.gguf` final.",
    )
    parser.add_argument(
        "--outtype",
        type=str,
        default="f16",
        choices=["f32", "f16", "bf16", "q8_0"],
        help="Tipo de saída GGUF (padrão: f16).",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=Path("/home/mancha/llama.cpp"),
        help="Diretório local do clone do llama.cpp.",
    )
    args = parser.parse_args()

    hf_dtype = "bf16" if args.outtype == "bf16" else "fp16"
    print(f"[1/2] Exportando checkpoint -> Hugging Face ({args.hf_dir})...")
    export_checkpoint_to_hf(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        output_dir=args.hf_dir,
        dtype=hf_dtype,
    )

    print(f"[2/2] Convertendo Hugging Face -> GGUF ({args.outfile})...")
    gguf_path = convert_hf_dir_to_gguf(
        hf_dir=args.hf_dir,
        outfile=args.outfile,
        llama_cpp_dir=args.llama_cpp_dir,
        outtype=args.outtype,
    )
    size_mb = gguf_path.stat().st_size / (1024**2)
    print(f"\n[OK] GGUF gerado com sucesso: {gguf_path} ({size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
