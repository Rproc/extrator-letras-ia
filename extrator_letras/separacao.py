"""Isolamento vocal local usando audio-separator (BS-RoFormer / Mel-Band RoFormer)."""

from __future__ import annotations

import gc
import hashlib
import logging
import re
import shutil
from pathlib import Path

from .ambiente import configurar_dlls_cuda
from .config import (
    MODELO_SEPARACAO_PADRAO,
    PASTA_CACHE_VOCAIS_PADRAO,
    PASTA_MODELOS_PADRAO,
    resolver_modelo_separacao,
)


def _nome_seguro(texto: str) -> str:
    limpo = re.sub(r'[<>:"/\\|?*]+', "_", texto).strip(" .")
    return limpo[:120] or "faixa"


def caminho_cache_vocal(
    arquivo_audio: Path,
    pasta_cache: Path,
    modelo_checkpoint: str,
    formato: str = "FLAC",
) -> Path:
    """Calcula caminho determinístico de cache do vocal isolado."""
    st = arquivo_audio.stat()
    chave = f"{arquivo_audio.name}|{st.st_size}|{int(st.st_mtime)}|{modelo_checkpoint}"
    h = hashlib.sha1(chave.encode("utf-8")).hexdigest()[:10]
    ext = formato.lower().lstrip(".")
    return pasta_cache / f"{_nome_seguro(arquivo_audio.stem)}_{h}_vocals.{ext}"


class IsoladorVocal:
    """Wrapper sobre audio-separator mantendo o modelo em VRAM durante todo o lote."""

    def __init__(
        self,
        modelo: str = MODELO_SEPARACAO_PADRAO,
        pasta_modelos: Path = PASTA_MODELOS_PADRAO,
        pasta_cache: Path = PASTA_CACHE_VOCAIS_PADRAO,
        formato_saida: str = "FLAC",
        usar_autocast: bool = True,
    ) -> None:
        configurar_dlls_cuda()
        self.modelo_checkpoint = resolver_modelo_separacao(modelo)
        self.pasta_modelos = Path(pasta_modelos) / "audio_separator"
        self.pasta_cache = Path(pasta_cache)
        self.formato_saida = formato_saida.upper()
        self.usar_autocast = usar_autocast
        self._separator = None

    def _carregar(self) -> None:
        if self._separator is not None:
            return
        self.pasta_modelos.mkdir(parents=True, exist_ok=True)
        self.pasta_cache.mkdir(parents=True, exist_ok=True)

        from audio_separator.separator import Separator

        self._separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(self.pasta_modelos),
            output_dir=str(self.pasta_cache),
            output_format=self.formato_saida,
            output_single_stem="Vocals",
            use_autocast=self.usar_autocast,
        )
        self._separator.load_model(model_filename=self.modelo_checkpoint)

    def separar(self, arquivo_audio: Path, forcar: bool = False) -> tuple[Path, bool]:
        """Isola o vocal de `arquivo_audio` e retorna `(caminho_stem, veio_do_cache)`."""
        arquivo_audio = arquivo_audio.resolve()
        self.pasta_cache.mkdir(parents=True, exist_ok=True)
        destino = caminho_cache_vocal(
            arquivo_audio,
            self.pasta_cache,
            self.modelo_checkpoint,
            formato=self.formato_saida,
        )
        if destino.is_file() and destino.stat().st_size > 0 and not forcar:
            return destino, True

        self._carregar()
        assert self._separator is not None

        gerados = self._separator.separate(str(arquivo_audio))
        if not gerados:
            raise RuntimeError(f"audio-separator não gerou arquivo de vocal para: {arquivo_audio}")

        # audio-separator retorna caminhos relativos ao output_dir ou absolutos
        primeiro = Path(gerados[0])
        if not primeiro.is_absolute():
            primeiro = self.pasta_cache / primeiro

        if not primeiro.is_file():
            raise FileNotFoundError(f"Stem vocal esperado não encontrado em: {primeiro}")

        if primeiro.resolve() != destino.resolve():
            shutil.move(str(primeiro), str(destino))

        # Remove stems extras se algum modelo retornar mais de um arquivo
        for extra in gerados[1:]:
            p_extra = Path(extra)
            if not p_extra.is_absolute():
                p_extra = self.pasta_cache / p_extra
            if p_extra.is_file() and p_extra.resolve() != destino.resolve():
                p_extra.unlink(missing_ok=True)

        return destino, False

    def liberar(self) -> None:
        """Descarrega o modelo e limpa a VRAM antes da etapa do Whisper."""
        self._separator = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
