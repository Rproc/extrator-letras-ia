"""Isolamento vocal e De-Reverb local via audio-separator (sem modelos Meta)."""

from __future__ import annotations

import gc
import hashlib
import logging
import re
import shutil
from pathlib import Path

from .ambiente import configurar_dlls_cuda
from .config import (
    MODELO_DEREVERB_PADRAO,
    MODELO_SEPARACAO_PADRAO,
    PASTA_CACHE_VOCAIS_PADRAO,
    PASTA_MODELOS_PADRAO,
    resolver_modelo_dereverb,
    resolver_modelo_separacao,
)


def _nome_seguro(texto: str) -> str:
    limpo = re.sub(r'[<>:"/\\|?*]+', "_", texto).strip(" .")
    return limpo[:120] or "faixa"


def caminho_cache_vocal(
    arquivo_audio: Path,
    pasta_cache: Path,
    modelo_checkpoint: str,
    sufixo: str = "vocals",
    formato: str = "FLAC",
) -> Path:
    """Calcula caminho determinístico de cache para o stem isolado ou seco."""
    st = arquivo_audio.stat()
    chave = (
        f"{arquivo_audio.name}|{st.st_size}|{int(st.st_mtime)}|{modelo_checkpoint}"
        if sufixo == "vocals"
        else f"{arquivo_audio.name}|{st.st_size}|{int(st.st_mtime)}|{modelo_checkpoint}|{sufixo}"
    )
    h = hashlib.sha1(chave.encode("utf-8")).hexdigest()[:10]
    ext = formato.lower().lstrip(".")
    return pasta_cache / f"{_nome_seguro(arquivo_audio.stem)}_{h}_{sufixo}.{ext}"


class IsoladorVocal:
    """Wrapper sobre audio-separator para isolamento vocal (BS-RoFormer) e De-Reverb."""

    def __init__(
        self,
        modelo: str = MODELO_SEPARACAO_PADRAO,
        pasta_modelos: Path = PASTA_MODELOS_PADRAO,
        pasta_cache: Path = PASTA_CACHE_VOCAIS_PADRAO,
        formato_saida: str = "FLAC",
        usar_autocast: bool = True,
        stem_unico: str = "Vocals",
        sufixo_cache: str = "vocals",
        eh_dereverb: bool = False,
    ) -> None:
        configurar_dlls_cuda()
        self.modelo_checkpoint = (
            resolver_modelo_dereverb(modelo) if eh_dereverb else resolver_modelo_separacao(modelo)
        )
        self.pasta_modelos = Path(pasta_modelos) / "audio_separator"
        self.pasta_cache = Path(pasta_cache)
        self.formato_saida = formato_saida.upper()
        self.usar_autocast = usar_autocast
        self.stem_unico = stem_unico
        self.sufixo_cache = sufixo_cache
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
            output_single_stem=self.stem_unico,
            use_autocast=self.usar_autocast,
        )
        self._separator.load_model(model_filename=self.modelo_checkpoint)

    def separar(self, arquivo_audio: Path, forcar: bool = False) -> tuple[Path, bool]:
        """Processa `arquivo_audio` e retorna `(caminho_saida, veio_do_cache)`."""
        arquivo_audio = arquivo_audio.resolve()
        self.pasta_cache.mkdir(parents=True, exist_ok=True)
        destino = caminho_cache_vocal(
            arquivo_audio,
            self.pasta_cache,
            self.modelo_checkpoint,
            sufixo=self.sufixo_cache,
            formato=self.formato_saida,
        )
        if destino.is_file() and destino.stat().st_size > 0 and not forcar:
            return destino, True

        self._carregar()
        assert self._separator is not None

        gerados = self._separator.separate(str(arquivo_audio))
        if not gerados:
            raise RuntimeError(f"audio-separator não gerou saída para: {arquivo_audio}")

        # Escolhe o arquivo correspondente ao stem desejado (fallback: primeiro arquivo)
        candidatos = [
            Path(g) if Path(g).is_absolute() else (self.pasta_cache / g)
            for g in gerados
        ]
        alvo = next(
            (p for p in candidatos if self.stem_unico.lower() in p.name.lower() and p.is_file()),
            candidatos[0],
        )

        if not alvo.is_file():
            raise FileNotFoundError(f"Stem esperado não encontrado em: {alvo}")

        if alvo.resolve() != destino.resolve():
            shutil.move(str(alvo), str(destino))

        for extra in candidatos:
            if extra.is_file() and extra.resolve() != destino.resolve():
                extra.unlink(missing_ok=True)

        return destino, False

    def liberar(self) -> None:
        """Descarrega o modelo e limpa a VRAM antes da próxima fase."""
        self._separator = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def criar_dereverb(
    modelo: str = MODELO_DEREVERB_PADRAO,
    pasta_modelos: Path = PASTA_MODELOS_PADRAO,
    pasta_cache: Path = PASTA_CACHE_VOCAIS_PADRAO,
    formato_saida: str = "FLAC",
) -> IsoladorVocal:
    """Instancia um processador De-Reverb/De-Echo para secar vocais isolados."""
    checkpoint = resolver_modelo_dereverb(modelo)
    stem_unico = "no reverb" if checkpoint.lower().endswith(".pth") else "noreverb"
    return IsoladorVocal(
        modelo=modelo,
        pasta_modelos=pasta_modelos,
        pasta_cache=pasta_cache,
        formato_saida=formato_saida,
        stem_unico=stem_unico,
        sufixo_cache="dry",
        eh_dereverb=True,
    )
