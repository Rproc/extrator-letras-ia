"""Configurações centrais e catálogo de modelos (100% livre de modelos da Meta)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parent.parent

# Pastas padrão de trabalho (todas ignoradas no .gitignore)
PASTA_MODELOS_PADRAO = RAIZ_PROJETO / "modelos"
PASTA_CACHE_VOCAIS_PADRAO = RAIZ_PROJETO / "cache_vocais"
PASTA_REVISAO_PADRAO = RAIZ_PROJETO / "revisao"
PASTA_RELATORIOS_PADRAO = RAIZ_PROJETO / "relatorios"

# Extensões de áudio suportadas (compatível com auditoria_letras.py)
EXTENSOES_AUDIO = {
    ".mp3", ".flac", ".m4a", ".mp4", ".m4b", ".ogg", ".oga", ".opus",
    ".wma", ".asf", ".ape", ".mpc", ".wv", ".aiff", ".aif", ".dsf",
    ".dsd", ".wav",
}

CHAVES_LETRA_GENERICAS = {
    "lyrics", "unsyncedlyrics", "unsynced lyrics", "syncedlyrics", "wm/lyrics",
}

DESCS_TXXX_LETRA = {
    "lyrics", "lyric", "unsyncedlyrics", "unsynchronized lyrics",
    "unsynced lyrics", "syncedlyrics",
}

MARCADOR_INSTRUMENTAL = "[Instrumental]"

# Modelos de isolamento vocal permitidos (zero modelos da Meta — Demucs explicitamente banido)
MODELOS_SEPARACAO = {
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer": "vocals_mel_band_roformer.ckpt",
    "mdx23c": "MDX23C-8KFFT-InstVoc_HQ.ckpt",
    "mdx_onnx": "UVR-MDX-NET-Voc_FT.onnx",
}
MODELO_SEPARACAO_PADRAO = "bs_roformer"

TERMOS_PROIBIDOS_META = ("demucs", "htdemucs", "mdx_extra_q", "llama", "wav2vec", "seamless")

# Modelos de transcrição (OpenAI Whisper via SYSTRAN faster-whisper / CTranslate2)
MODELOS_WHISPER = {
    "large-v3": "large-v3",
    "large-v3-turbo": "large-v3-turbo",
    "medium": "medium",
}
MODELO_WHISPER_PADRAO = "large-v3"

# Caminhos candidatos para o kid3-cli no Windows
CANDIDATOS_KID3 = [
    Path(r"C:\Program Files\kid3\kid3-cli.exe"),
    Path(r"C:\Program Files (x86)\kid3\kid3-cli.exe"),
]


def resolver_modelo_separacao(nome: str) -> str:
    """Resolve um apelido ou nome de checkpoint, bloqueando modelos da Meta."""
    chave = nome.strip()
    lower = chave.lower()
    if any(termo in lower for termo in TERMOS_PROIBIDOS_META):
        raise ValueError(
            f"Modelo '{nome}' bloqueado pela política sem modelos da Meta. "
            f"Use um dos modelos permitidos: {', '.join(MODELOS_SEPARACAO)}."
        )
    return MODELOS_SEPARACAO.get(lower, chave)


def resolver_modelo_whisper(nome: str) -> str:
    """Resolve o nome do modelo Whisper, bloqueando modelos da Meta."""
    chave = nome.strip()
    lower = chave.lower()
    if any(termo in lower for termo in TERMOS_PROIBIDOS_META):
        raise ValueError(
            f"Modelo '{nome}' bloqueado pela política sem modelos da Meta."
        )
    return MODELOS_WHISPER.get(lower, chave)


def localizar_kid3_cli(caminho_explicito: str | Path | None = None) -> Path | None:
    """Encontra o executável kid3-cli no PATH ou nos diretórios padrão do Windows."""
    if caminho_explicito:
        p = Path(caminho_explicito)
        return p if p.is_file() else None

    env_path = os.environ.get("KID3_CLI")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    no_path = shutil.which("kid3-cli")
    if no_path:
        return Path(no_path)

    for candidato in CANDIDATOS_KID3:
        if candidato.is_file():
            return candidato
    return None
