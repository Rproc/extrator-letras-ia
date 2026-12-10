"""Transcrição vocal/musical local via Qwen3-ASR (Alibaba, Apache 2.0, zero Meta/Whisper)."""

from __future__ import annotations

import gc
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .ambiente import configurar_dlls_cuda
from .config import (
    MARCADOR_INSTRUMENTAL,
    MODELO_ASR_PADRAO,
    PASTA_MODELOS_PADRAO,
    normalizar_idioma_qwen,
    resolver_modelo_asr,
)


@dataclass
class SegmentoLetra:
    inicio: float
    fim: float
    texto: str


@dataclass
class ResultadoTranscricao:
    texto: str
    lrc: str
    segmentos: list[SegmentoLetra]
    idioma: str
    duracao_seg: float
    duracao_vocal_seg: float
    sugestao_instrumental: bool
    modelo: str
    dispositivo: str
    modo: str
    blocos_vocais: int = 0


def formatar_timestamp_lrc(segundos: float) -> str:
    segundos = max(0.0, float(segundos))
    minutos = int(segundos // 60)
    resto = segundos - (minutos * 60)
    return f"[{minutos:02d}:{resto:05.2f}]"


def formatar_letra_em_versos(texto: str) -> str:
    """Quebra a saída corrida do ASR em versos legíveis (uma frase por linha)."""
    limpo = re.sub(r"\s+", " ", (texto or "")).strip()
    if not limpo:
        return ""
    # Quebra após pontuação final (. ! ?) seguida de espaço e nova palavra/letra
    linhas = re.split(r"(?<=[.!?])\s+", limpo)
    versos = [ln.strip() for ln in linhas if ln.strip()]
    return "\n".join(versos)


def carregar_audio_mono_16k(arquivo_audio: Path) -> np.ndarray:
    """Carrega qualquer áudio em mono float32 a 16 kHz."""
    sr_alvo = 16000
    try:
        dados, sr = sf.read(str(arquivo_audio), dtype="float32", always_2d=True)
        mono = dados.mean(axis=1, dtype=np.float32)
        if sr != sr_alvo:
            import soxr

            mono = soxr.resample(mono, sr, sr_alvo, quality="HQ").astype(np.float32, copy=False)
        return np.ascontiguousarray(mono, dtype=np.float32)
    except Exception:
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


def normalizar_pico(audio: np.ndarray, alvo: float = 0.89) -> np.ndarray:
    pico = float(np.max(np.abs(audio))) if audio.size else 0.0
    if pico <= 1e-4:
        return audio.astype(np.float32, copy=False)
    return (audio * (alvo / pico)).astype(np.float32, copy=False)


def segmentar_blocos_vocais(
    audio: np.ndarray,
    sr: int = 16000,
    janela_ms: float = 50.0,
    limiar_relativo: float = 0.11,
    limiar_minimo_rms: float = 0.008,
    pausa_uniao_seg: float = 2.5,
    duracao_minima_seg: float = 0.6,
    padding_seg: float = 0.35,
    duracao_maxima_bloco_seg: float = 999.0,
) -> list[tuple[float, float]]:
    """Detecta regiões com voz ativa no stem vocal seco via envoltória RMS."""
    if audio.size == 0 or sr <= 0:
        return []

    passo = max(1, int(sr * (janela_ms / 1000.0)))
    n_quadros = len(audio) // passo
    if n_quadros == 0:
        return []

    quadros = audio[: n_quadros * passo].reshape(n_quadros, passo)
    rms = np.sqrt(np.mean(quadros**2, axis=1))
    ativos_nao_nulos = rms[rms > 1e-5]
    if ativos_nao_nulos.size == 0:
        return []

    pico_rms = float(np.percentile(ativos_nao_nulos, 95))
    limiar = max(limiar_minimo_rms, pico_rms * limiar_relativo)
    mascara = rms > limiar

    intervalos: list[list[int]] = []
    em_bloco = False
    inicio = 0
    for idx, ativo in enumerate(mascara):
        if ativo and not em_bloco:
            inicio = idx
            em_bloco = True
        elif not ativo and em_bloco:
            intervalos.append([inicio, idx])
            em_bloco = False
    if em_bloco:
        intervalos.append([inicio, n_quadros])

    if not intervalos:
        return []

    seg_por_quadro = passo / float(sr)
    gap_quadros = int(pausa_uniao_seg / seg_por_quadro)
    pad_quadros = int(padding_seg / seg_por_quadro)
    overlap_corte = int(0.20 / seg_por_quadro)

    unidos: list[list[int]] = []
    for s, e in intervalos:
        if unidos and (s - unidos[-1][1]) <= gap_quadros:
            unidos[-1][1] = e
        else:
            unidos.append([s, e])

    blocos: list[tuple[float, float]] = []
    for s, e in unidos:
        if (e - s) * seg_por_quadro < duracao_minima_seg:
            continue
        ps = max(0, s - pad_quadros)
        pe = min(n_quadros, e + pad_quadros)

        cur = ps
        while (pe - cur) * seg_por_quadro > duracao_maxima_bloco_seg:
            win_lo = cur + int((duracao_maxima_bloco_seg * 0.5) / seg_por_quadro)
            win_hi = min(pe, cur + int((duracao_maxima_bloco_seg * 0.95) / seg_por_quadro))
            if win_hi <= win_lo:
                break
            corte = win_lo + int(np.argmin(rms[win_lo:win_hi]))
            blocos.append((round(cur * seg_por_quadro, 3), round(corte * seg_por_quadro, 3)))
            cur = max(cur + 1, corte - overlap_corte)
        blocos.append((round(cur * seg_por_quadro, 3), round(pe * seg_por_quadro, 3)))

    return blocos


def compactar_audio_vocal(
    audio: np.ndarray,
    blocos: list[tuple[float, float]],
    sr: int = 16000,
    silencio_entre_blocos_seg: float = 1.0,
) -> np.ndarray:
    """Comprime intros/solos silenciosos para pausas curtas mantendo contexto da música inteira."""
    if not blocos:
        return np.zeros(0, dtype=np.float32)

    silencio = np.zeros(int(silencio_entre_blocos_seg * sr), dtype=np.float32)
    partes: list[np.ndarray] = []
    for idx, (cs, ce) in enumerate(blocos):
        trecho = audio[int(cs * sr) : int(ce * sr)]
        if trecho.size == 0:
            continue
        if partes and silencio.size > 0:
            partes.append(silencio)
        partes.append(trecho)
    return np.concatenate(partes) if partes else np.zeros(0, dtype=np.float32)


def _resolver_dispositivo(dispositivo: str) -> str:
    req = dispositivo.lower().strip()
    if req == "cpu":
        return "cpu"
    import torch

    tem_cuda = bool(torch.cuda.is_available())
    if req == "cuda":
        if not tem_cuda:
            raise RuntimeError("CUDA foi solicitado explicitamente, mas não está disponível no PyTorch.")
        return "cuda:0"
    return "cuda:0" if tem_cuda else "cpu"


class TranscritorVocal:
    """Transcritor local de letras usando Qwen3-ASR (1.7B / 0.6B)."""

    def __init__(
        self,
        modelo: str = MODELO_ASR_PADRAO,
        dispositivo: str = "auto",
        max_new_tokens: int = 2048,
        pasta_modelos: Path = PASTA_MODELOS_PADRAO,
    ) -> None:
        configurar_dlls_cuda()
        self.modelo_id = resolver_modelo_asr(modelo)
        self.dispositivo = _resolver_dispositivo(dispositivo)
        self.max_new_tokens = max_new_tokens
        self.pasta_modelos = Path(pasta_modelos) / "qwen_asr"
        self._model = None

    def _carregar(self) -> None:
        if self._model is not None:
            return
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        import torch
        from qwen_asr import Qwen3ASRModel

        dtype = torch.bfloat16 if self.dispositivo.startswith("cuda") else torch.float32
        self._model = Qwen3ASRModel.from_pretrained(
            self.modelo_id,
            dtype=dtype,
            device_map=self.dispositivo,
            max_inference_batch_size=8,
            max_new_tokens=self.max_new_tokens,
        )

    def transcrever(
        self,
        arquivo_vocal: Path,
        idioma: str | None = None,
        modo: str = "compactado",
    ) -> ResultadoTranscricao:
        """Transcreve o vocal seco com Qwen3-ASR.

        Modos suportados:
        - `compactado` (padrão): normaliza e comprime silêncios longos (solos/intros) para 1s,
          preservando contexto de música inteira (melhor qualidade + velocidade).
        - `blocos`: transcreve cada estrofe/bloco RMS separadamente, gerando `.lrc` com timestamps.
        - `inteiro`: passa o áudio vocal normalizado inteiro sem cortar silêncios.
        """
        self._carregar()
        assert self._model is not None

        audio_16k = carregar_audio_mono_16k(arquivo_vocal)
        duracao_total = round(len(audio_16k) / 16000.0, 2)
        audio_norm = normalizar_pico(audio_16k)
        idioma_qwen = normalizar_idioma_qwen(idioma)

        modo_norm = modo.strip().lower()
        if modo_norm == "blocos":
            blocos = segmentar_blocos_vocais(
                audio_norm,
                sr=16000,
                pausa_uniao_seg=2.0,
                duracao_maxima_bloco_seg=35.0,
            )
            if not blocos:
                return self._resultado_instrumental(duracao_total, idioma_qwen or "", modo_norm)

            entradas = [
                (normalizar_pico(audio_norm[int(cs * 16000) : int(ce * 16000)]), 16000)
                for cs, ce in blocos
            ]
            saidas = self._model.transcribe(audio=entradas, language=idioma_qwen)

            segmentos: list[SegmentoLetra] = []
            idiomas_detectados: list[str] = []
            for (cs, ce), res in zip(blocos, saidas):
                txt = re.sub(r"\s+", " ", (res.text or "")).strip()
                if not txt:
                    continue
                if res.language:
                    idiomas_detectados.append(str(res.language))
                segmentos.append(SegmentoLetra(inicio=cs, fim=ce, texto=txt))

            if not segmentos:
                return self._resultado_instrumental(duracao_total, idioma_qwen or "", modo_norm)

            linhas_txt: list[str] = []
            linhas_lrc: list[str] = []
            for seg in segmentos:
                linhas_txt.append(formatar_letra_em_versos(seg.texto))
                linhas_lrc.append(f"{formatar_timestamp_lrc(seg.inicio)} {seg.texto}")

            idioma_final = idioma_qwen or (
                max(set(idiomas_detectados), key=idiomas_detectados.count) if idiomas_detectados else ""
            )
            dur_vocal = round(sum(ce - cs for cs, ce in blocos), 2)
            return ResultadoTranscricao(
                texto="\n\n".join(linhas_txt).strip(),
                lrc="\n".join(linhas_lrc).strip(),
                segmentos=segmentos,
                idioma=idioma_final,
                duracao_seg=duracao_total,
                duracao_vocal_seg=dur_vocal,
                sugestao_instrumental=False,
                modelo=self.modelo_id,
                dispositivo=self.dispositivo,
                modo=modo_norm,
                blocos_vocais=len(blocos),
            )

        # Modos de contexto completo (`compactado` ou `inteiro`)
        blocos = segmentar_blocos_vocais(
            audio_norm,
            sr=16000,
            pausa_uniao_seg=2.5,
            duracao_maxima_bloco_seg=999.0,
        )
        if not blocos:
            return self._resultado_instrumental(duracao_total, idioma_qwen or "", modo_norm)

        if modo_norm == "compactado":
            alvo_audio = compactar_audio_vocal(audio_norm, blocos, sr=16000, silencio_entre_blocos_seg=1.0)
        else:
            alvo_audio = audio_norm

        dur_vocal = round(len(alvo_audio) / 16000.0, 2)
        saidas = self._model.transcribe(audio=[(alvo_audio, 16000)], language=idioma_qwen)
        bruto = (saidas[0].text or "").strip() if saidas else ""
        idioma_final = idioma_qwen or (str(saidas[0].language or "") if saidas else "")

        if not bruto:
            return self._resultado_instrumental(duracao_total, idioma_final, modo_norm)

        texto_formatado = formatar_letra_em_versos(bruto)
        segmentos = [
            SegmentoLetra(inicio=blocos[0][0], fim=blocos[-1][1], texto=linha)
            for linha in texto_formatado.splitlines()
            if linha.strip()
        ]

        return ResultadoTranscricao(
            texto=texto_formatado,
            lrc="",
            segmentos=segmentos,
            idioma=idioma_final,
            duracao_seg=duracao_total,
            duracao_vocal_seg=dur_vocal,
            sugestao_instrumental=False,
            modelo=self.modelo_id,
            dispositivo=self.dispositivo,
            modo=modo_norm,
            blocos_vocais=len(blocos),
        )

    def _resultado_instrumental(self, duracao_total: float, idioma: str, modo: str) -> ResultadoTranscricao:
        return ResultadoTranscricao(
            texto=MARCADOR_INSTRUMENTAL,
            lrc="",
            segmentos=[],
            idioma=idioma,
            duracao_seg=duracao_total,
            duracao_vocal_seg=0.0,
            sugestao_instrumental=True,
            modelo=self.modelo_id,
            dispositivo=self.dispositivo,
            modo=modo,
            blocos_vocais=0,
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
