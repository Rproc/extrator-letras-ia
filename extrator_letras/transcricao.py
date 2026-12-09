"""Transcrição de vocais isolados via faster-whisper (OpenAI Whisper / CTranslate2)."""

from __future__ import annotations

import gc
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf

from .ambiente import configurar_dlls_cuda
from .config import (
    MARCADOR_INSTRUMENTAL,
    MODELO_WHISPER_PADRAO,
    PASTA_MODELOS_PADRAO,
    resolver_modelo_whisper,
)

# Alucinações clássicas do Whisper em trechos silenciosos ou instrumentais
ALUCINACOES_CONHECIDAS = {
    "thank you",
    "thank you.",
    "thank you!",
    "thank you for watching",
    "thank you for watching.",
    "thanks for watching",
    "thanks for watching.",
    "thanks for listening",
    "thanks for listening.",
    "please subscribe",
    "subscribe",
    "like and subscribe",
    "subtitles by",
    "obrigado",
    "obrigado.",
    "obrigado por assistir",
    "obrigado por assistir.",
    "legendas pela comunidade amara.org",
    "amara.org",
    "you",
    "you.",
    "bye",
    "bye.",
    "bye-bye",
    "music",
    "[music]",
    "(music)",
    "♪",
    "♫",
}


@dataclass
class SegmentoLetra:
    inicio: float
    fim: float
    texto: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0


@dataclass
class ResultadoTranscricao:
    texto: str
    lrc: str
    segmentos: list[SegmentoLetra]
    idioma: str
    probabilidade_idioma: float
    duracao_seg: float
    sugestao_instrumental: bool
    modelo: str
    dispositivo: str
    compute_type: str


def _normalizar_para_filtro(texto: str) -> str:
    limpo = re.sub(r"\s+", " ", texto).strip().lower()
    return limpo


def eh_alucinacao_isolada(texto: str, no_speech_prob: float, avg_logprob: float) -> bool:
    """Identifica artefatos típicos de alucinação do Whisper em trechos musicais."""
    norm = _normalizar_para_filtro(texto)
    if not norm:
        return True
    if norm in ALUCINACOES_CONHECIDAS:
        return True
    # Apenas pontuação, símbolos musicais ou onomatopeias vazias
    if not re.search(r"[a-zA-Z0-9\u00C0-\u024F\u0400-\u04FF]", norm):
        return True
    if any(frase in norm for frase in ("amara.org", "subtitles by", "thanks for watching", "thank you for watching")):
        return True
    if no_speech_prob >= 0.78 and avg_logprob <= -0.9:
        return True
    return False


def filtrar_segmentos(
    segmentos: Iterable[SegmentoLetra],
    max_repeticoes_consecutivas: int = 4,
) -> list[SegmentoLetra]:
    """Remove alucinações e loops patológicos preservando refrões legítimos."""
    filtrados: list[SegmentoLetra] = []
    ultimo_norm = ""
    repeticoes = 0

    for seg in segmentos:
        texto = re.sub(r"\s+", " ", seg.texto).strip()
        if eh_alucinacao_isolada(texto, seg.no_speech_prob, seg.avg_logprob):
            continue
        if seg.compression_ratio >= 2.8 and seg.avg_logprob <= -0.8:
            continue

        norm = _normalizar_para_filtro(texto)
        if norm == ultimo_norm:
            repeticoes += 1
            if repeticoes > max_repeticoes_consecutivas:
                continue
        else:
            ultimo_norm = norm
            repeticoes = 1

        filtrados.append(
            SegmentoLetra(
                inicio=seg.inicio,
                fim=seg.fim,
                texto=texto,
                avg_logprob=seg.avg_logprob,
                no_speech_prob=seg.no_speech_prob,
                compression_ratio=seg.compression_ratio,
            )
        )

    return filtrados


def formatar_timestamp_lrc(segundos: float) -> str:
    segundos = max(0.0, float(segundos))
    minutos = int(segundos // 60)
    resto = segundos - (minutos * 60)
    return f"[{minutos:02d}:{resto:05.2f}]"


def montar_texto_e_lrc(
    segmentos: list[SegmentoLetra],
    pausa_estrofe_seg: float = 4.0,
) -> tuple[str, str]:
    """Converte segmentos filtrados em texto plano com estrofes e formato LRC."""
    if not segmentos:
        return "", ""

    linhas_txt: list[str] = []
    linhas_lrc: list[str] = []
    fim_anterior: float | None = None

    for seg in segmentos:
        if fim_anterior is not None and (seg.inicio - fim_anterior) >= pausa_estrofe_seg:
            linhas_txt.append("")
        linhas_txt.append(seg.texto)
        linhas_lrc.append(f"{formatar_timestamp_lrc(seg.inicio)} {seg.texto}")
        fim_anterior = seg.fim

    return "\n".join(linhas_txt).strip(), "\n".join(linhas_lrc).strip()


def _detectar_dispositivo_padrao(dispositivo: str) -> tuple[str, str]:
    req = dispositivo.lower().strip()
    if req == "cpu":
        return "cpu", "int8"

    try:
        import ctranslate2

        tem_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        tem_cuda = False

    if req == "cuda":
        if not tem_cuda:
            raise RuntimeError("CUDA foi solicitado explicitamente, mas não há GPU CUDA disponível no CTranslate2.")
        return "cuda", "float16"

    if tem_cuda:
        return "cuda", "float16"
    return "cpu", "int8"


def carregar_audio_mono_16k(arquivo_audio: Path) -> np.ndarray:
    """Carrega qualquer áudio em mono float32 a 16 kHz sem depender do PyAV."""
    sr_alvo = 16000
    try:
        dados, sr = sf.read(str(arquivo_audio), dtype="float32", always_2d=True)
        mono = dados.mean(axis=1, dtype=np.float32)
        if sr != sr_alvo:
            import soxr

            mono = soxr.resample(mono, sr, sr_alvo, quality="HQ").astype(np.float32, copy=False)
        return np.ascontiguousarray(mono, dtype=np.float32)
    except Exception:
        # Fallback via FFmpeg para formatos que o libsndfile não abre diretamente
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(arquivo_audio),
            "-ac",
            "1",
            "-ar",
            str(sr_alvo),
            "-f",
            "f32le",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(res.stdout, dtype=np.float32).copy()


class TranscritorVocal:
    """Wrapper sobre faster-whisper configurado para vocais musicais."""

    def __init__(
        self,
        modelo: str = MODELO_WHISPER_PADRAO,
        dispositivo: str = "auto",
        compute_type: str | None = None,
        pasta_modelos: Path = PASTA_MODELOS_PADRAO,
    ) -> None:
        configurar_dlls_cuda()
        self.modelo_nome = resolver_modelo_whisper(modelo)
        dev, ctype_padrao = _detectar_dispositivo_padrao(dispositivo)
        self.dispositivo = dev
        self.compute_type = compute_type or ctype_padrao
        self.pasta_modelos = Path(pasta_modelos) / "whisper"
        self._model = None

    def _carregar(self) -> None:
        if self._model is not None:
            return
        self.pasta_modelos.mkdir(parents=True, exist_ok=True)
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.modelo_nome,
            device=self.dispositivo,
            compute_type=self.compute_type,
            download_root=str(self.pasta_modelos),
        )

    def transcrever(
        self,
        arquivo_vocal: Path,
        idioma: str | None = None,
        usar_vad: bool = False,
        beam_size: int = 5,
        prompt_inicial: str | None = None,
        pausa_estrofe_seg: float = 4.0,
    ) -> ResultadoTranscricao:
        """Transcreve o áudio vocal isolado com filtros anti-alucinação."""
        self._carregar()
        assert self._model is not None

        vad_params = (
            {
                "threshold": 0.35,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 700,
                "speech_pad_ms": 300,
            }
            if usar_vad
            else None
        )

        audio_16k = carregar_audio_mono_16k(arquivo_vocal)

        seg_iter, info = self._model.transcribe(
            audio_16k,
            language=idioma,
            task="transcribe",
            beam_size=beam_size,
            best_of=beam_size,
            temperature=(0.0, 0.2, 0.4, 0.6),
            condition_on_previous_text=False,
            no_speech_threshold=0.65,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
            vad_filter=usar_vad,
            vad_parameters=vad_params,
            initial_prompt=prompt_inicial,
        )

        brutos = [
            SegmentoLetra(
                inicio=float(s.start),
                fim=float(s.end),
                texto=str(s.text or ""),
                avg_logprob=float(getattr(s, "avg_logprob", 0.0)),
                no_speech_prob=float(getattr(s, "no_speech_prob", 0.0)),
                compression_ratio=float(getattr(s, "compression_ratio", 1.0)),
            )
            for s in seg_iter
        ]

        filtrados = filtrar_segmentos(brutos)
        texto, lrc = montar_texto_e_lrc(filtrados, pausa_estrofe_seg=pausa_estrofe_seg)
        sugestao_instrumental = len(filtrados) == 0

        if sugestao_instrumental:
            texto = MARCADOR_INSTRUMENTAL

        return ResultadoTranscricao(
            texto=texto,
            lrc=lrc,
            segmentos=filtrados,
            idioma=str(getattr(info, "language", "") or ""),
            probabilidade_idioma=round(float(getattr(info, "language_probability", 0.0)), 4),
            duracao_seg=round(float(getattr(info, "duration", 0.0)), 2),
            sugestao_instrumental=sugestao_instrumental,
            modelo=self.modelo_nome,
            dispositivo=self.dispositivo,
            compute_type=self.compute_type,
        )

    def liberar(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
