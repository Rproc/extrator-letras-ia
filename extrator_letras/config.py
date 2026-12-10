"""Configurações centrais e catálogo de modelos (100% livre de modelos da Meta e sem Whisper)."""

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

# Modelos de isolamento vocal permitidos (zero modelos da Meta — Demucs bloqueado)
MODELOS_SEPARACAO = {
    "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer": "vocals_mel_band_roformer.ckpt",
    "mdx23c": "MDX23C-8KFFT-InstVoc_HQ.ckpt",
    "mdx_onnx": "UVR-MDX-NET-Voc_FT.onnx",
}
MODELO_SEPARACAO_PADRAO = "bs_roformer"

# Modelos de remoção de eco/reverb vocal (zero modelos da Meta)
MODELOS_DEREVERB = {
    "uvr_deecho_dereverb": "UVR-DeEcho-DeReverb.pth",
    "mel_band_dereverb": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "mel_band_dereverb_echo": "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
}
MODELO_DEREVERB_PADRAO = "uvr_deecho_dereverb"

# Modelos de transcrição vocal/musical (Alibaba Qwen3-ASR — Apache 2.0, zero Meta)
MODELOS_ASR = {
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
}
MODELO_ASR_PADRAO = "qwen3-asr-1.7b"

TERMOS_PROIBIDOS_META = ("demucs", "htdemucs", "mdx_extra_q", "llama", "wav2vec", "seamless")

# Mapeamento amigável de códigos ISO para os nomes aceitos pelo Qwen3-ASR
MAPA_IDIOMAS_QWEN = {
    "en": "English",
    "pt": "Portuguese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "nl": "Dutch",
    "sv": "Swedish",
    "pl": "Polish",
    "tr": "Turkish",
    "ar": "Arabic",
}

# Caminhos candidatos para o kid3-cli no Windows
CANDIDATOS_KID3 = [
    Path(r"C:\Program Files\kid3\kid3-cli.exe"),
    Path(r"C:\Program Files (x86)\kid3\kid3-cli.exe"),
]


def _validar_sem_meta(nome: str) -> None:
    lower = nome.strip().lower()
    if any(termo in lower for termo in TERMOS_PROIBIDOS_META):
        raise ValueError(
            f"Modelo '{nome}' bloqueado pela política sem modelos da Meta."
        )


def resolver_modelo_separacao(nome: str) -> str:
    """Resolve um apelido ou nome de checkpoint, bloqueando modelos da Meta."""
    _validar_sem_meta(nome)
    chave = nome.strip()
    return MODELOS_SEPARACAO.get(chave.lower(), chave)


def resolver_modelo_dereverb(nome: str) -> str:
    """Resolve um apelido ou checkpoint de De-Reverb, bloqueando modelos da Meta."""
    _validar_sem_meta(nome)
    chave = nome.strip()
    return MODELOS_DEREVERB.get(chave.lower(), chave)


def resolver_modelo_asr(nome: str) -> str:
    """Resolve o modelo Qwen3-ASR, bloqueando modelos da Meta."""
    _validar_sem_meta(nome)
    chave = nome.strip()
    return MODELOS_ASR.get(chave.lower(), chave)


def normalizar_idioma_qwen(idioma: str | None) -> str | None:
    """Converte código ISO ('en', 'pt', 'ru') ou nome completo para o formato do Qwen3-ASR."""
    if not idioma:
        return None
    limpo = idioma.strip()
    if not limpo:
        return None
    return MAPA_IDIOMAS_QWEN.get(limpo.lower(), limpo)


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
