"""Transcrição vocal via API do Gemini (google-genai) com rotação de chaves do .env."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import MARCADOR_INSTRUMENTAL, RAIZ_PROJETO
from .transcricao import (
    ResultadoTranscricao,
    SegmentoLetra,
    carregar_audio_mono_16k,
    compactar_audio_vocal,
    normalizar_pico,
    segmentar_blocos_vocais,
)

MODELO_GEMINI_PADRAO = "gemini-4-hydrogen"

_RE_COTA = re.compile(r"\b429\b|resource[\s_-]*exhausted|quota|rate[\s_-]*limit", re.I)
_RE_TRANSITORIO = re.compile(r"\b(500|502|503|504)\b|internal|timeout|timed out|unavailable|overloaded", re.I)

PROMPT_TRANSCRICAO_LETRA = """\
Você receberá uma faixa de áudio contendo APENAS o vocal isolado e seco de uma música.
Transcreva fielmente a letra cantada/falada exatamente como ouvida no áudio, no idioma original.

Regras obrigatórias:
1. Retorne APENAS um JSON válido no formato: {"idioma": "<idioma em inglês, ex: English, Portuguese, Russian>", "letra": "<texto da letra>"}.
2. Separe cada verso com quebra de linha (\\n) e estrofes com uma linha em branco (\\n\\n).
3. NÃO adicione rótulos como [Verse], [Chorus], [Intro] nem comentários extras.
4. Preserve repetições reais de refrão e palavras exatamente no idioma cantado.
5. Se realmente não houver nenhuma palavra cantada ou falada no áudio, retorne {"idioma": "", "letra": "[Instrumental]"}.
"""


def carregar_config_gemini(
    env_path: Path | None = None,
    modelo_override: str | None = None,
) -> tuple[str, list[str]]:
    """Carrega GEMINI_MODEL e lista de chaves (API_KEY_1..50 ou GEMINI_API_KEY) do .env."""
    from dotenv import dotenv_values

    caminho_env = Path(env_path) if env_path else (RAIZ_PROJETO / ".env")
    valores: dict[str, str] = {}
    if caminho_env.is_file():
        for k, v in dotenv_values(caminho_env).items():
            if v is not None:
                valores[k] = str(v).strip()

    def _get(chave: str) -> str:
        return (valores.get(chave) or os.environ.get(chave) or "").strip()

    modelo = (modelo_override or _get("GEMINI_MODEL") or MODELO_GEMINI_PADRAO).strip()

    chaves: list[str] = []
    for i in range(1, 51):
        val = _get(f"API_KEY_{i}")
        if val and val not in chaves:
            chaves.append(val)
    for fallback in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = _get(fallback)
        if val and val not in chaves:
            chaves.append(val)

    if not chaves:
        raise RuntimeError(
            f"Nenhuma chave Gemini encontrada (API_KEY_1..50 ou GEMINI_API_KEY) em '{caminho_env}'."
        )
    return modelo, chaves


def codificar_mp3_mono_bytes(audio_16k: np.ndarray, bitrate: str = "96k") -> bytes:
    """Codifica um array float32 mono 16 kHz em MP3 leve em memória via FFmpeg."""
    pcm = np.ascontiguousarray(audio_16k, dtype=np.float32).tobytes()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-f",
        "mp3",
        "pipe:1",
    ]
    res = subprocess.run(cmd, input=pcm, capture_output=True, check=True)
    return res.stdout


def parsear_resposta_gemini(texto_bruto: str) -> tuple[str, str]:
    """Extrai (idioma, letra) da resposta JSON ou texto plano do Gemini."""
    limpo = (texto_bruto or "").strip()
    if limpo.startswith("```"):
        limpo = re.sub(r"^```(?:json)?\s*", "", limpo)
        limpo = re.sub(r"\s*```$", "", limpo).strip()

    try:
        dados = json.loads(limpo)
        if isinstance(dados, dict):
            idioma = str(dados.get("idioma") or "").strip()
            letra = str(dados.get("letra") or "").replace("\r\n", "\n").strip()
            return idioma, letra
    except json.JSONDecodeError:
        pass

    return "", limpo.replace("\r\n", "\n").strip()


class TranscritorGemini:
    """Transcritor de vocais isolados via API do Gemini com rotação automática de chaves."""

    def __init__(
        self,
        modelo: str | None = None,
        env_path: Path | None = None,
        temperatura: float = 0.0,
    ) -> None:
        self.modelo_id, self._chaves = carregar_config_gemini(
            env_path=env_path,
            modelo_override=modelo,
        )
        self.temperatura = temperatura
        self._indice_chave = 0

    def _chamar_api(self, mp3_bytes: bytes, prompt: str) -> str:
        from google import genai
        from google.genai import types

        total_chaves = len(self._chaves)
        ultimo_erro: Exception | None = None

        for tentativa in range(total_chaves * 2):
            chave = self._chaves[self._indice_chave]
            self._indice_chave = (self._indice_chave + 1) % total_chaves
            try:
                client = genai.Client(api_key=chave)
                resp = client.models.generate_content(
                    model=self.modelo_id,
                    contents=[
                        types.Part.from_bytes(data=mp3_bytes, mime_type="audio/mp3"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=self.temperatura,
                        response_mime_type="application/json",
                    ),
                )
                return str(resp.text or "")
            except Exception as exc:
                ultimo_erro = exc
                msg = str(exc)
                if _RE_COTA.search(msg):
                    if tentativa + 1 < total_chaves * 2:
                        time.sleep(1.0)
                        continue
                elif _RE_TRANSITORIO.search(msg):
                    if tentativa + 1 < total_chaves * 2:
                        time.sleep(2.0)
                        continue
                raise

        raise RuntimeError(f"Todas as chaves Gemini falharam: {ultimo_erro}") from ultimo_erro

    def transcrever(
        self,
        arquivo_vocal: Path,
        idioma: str | None = None,
        modo: str = "compactado",
        artista: str = "",
        titulo: str = "",
    ) -> ResultadoTranscricao:
        """Compacta/normaliza o vocal seco, envia à API do Gemini e retorna ResultadoTranscricao."""
        audio_16k = carregar_audio_mono_16k(arquivo_vocal)
        duracao_total = round(len(audio_16k) / 16000.0, 2)
        audio_norm = normalizar_pico(audio_16k)

        blocos = segmentar_blocos_vocais(
            audio_norm,
            sr=16000,
            pausa_uniao_seg=2.5,
            duracao_maxima_bloco_seg=999.0,
        )
        if not blocos:
            return ResultadoTranscricao(
                texto=MARCADOR_INSTRUMENTAL,
                lrc="",
                segmentos=[],
                idioma=idioma or "",
                duracao_seg=duracao_total,
                duracao_vocal_seg=0.0,
                sugestao_instrumental=True,
                modelo=self.modelo_id,
                dispositivo="api_gemini",
                modo=modo,
                blocos_vocais=0,
            )

        modo_norm = modo.strip().lower()
        alvo_audio = (
            compactar_audio_vocal(audio_norm, blocos, sr=16000, silencio_entre_blocos_seg=1.0)
            if modo_norm != "inteiro"
            else audio_norm
        )
        dur_vocal = round(len(alvo_audio) / 16000.0, 2)

        bitrate = "64k" if dur_vocal > 900 else "96k"
        mp3_bytes = codificar_mp3_mono_bytes(alvo_audio, bitrate=bitrate)

        prompt = PROMPT_TRANSCRICAO_LETRA
        if idioma:
            prompt += f"\nIdioma esperado da música: {idioma}."
        if artista or titulo:
            prompt += (
                f"\nContexto (apenas referência, NÃO invente letras da memória — transcreva SOMENTE o que ouvir): "
                f"{artista} - {titulo}."
            )

        bruto = self._chamar_api(mp3_bytes, prompt)
        idioma_det, letra = parsear_resposta_gemini(bruto)
        idioma_final = idioma or idioma_det

        eh_inst = (not letra) or (letra.strip().lower() == MARCADOR_INSTRUMENTAL.lower())
        if eh_inst:
            return ResultadoTranscricao(
                texto=MARCADOR_INSTRUMENTAL,
                lrc="",
                segmentos=[],
                idioma=idioma_final,
                duracao_seg=duracao_total,
                duracao_vocal_seg=dur_vocal,
                sugestao_instrumental=True,
                modelo=self.modelo_id,
                dispositivo="api_gemini",
                modo=modo_norm,
                blocos_vocais=len(blocos),
            )

        segmentos = [
            SegmentoLetra(inicio=blocos[0][0], fim=blocos[-1][1], texto=ln.strip())
            for ln in letra.splitlines()
            if ln.strip()
        ]
        return ResultadoTranscricao(
            texto=letra,
            lrc="",
            segmentos=segmentos,
            idioma=idioma_final,
            duracao_seg=duracao_total,
            duracao_vocal_seg=dur_vocal,
            sugestao_instrumental=False,
            modelo=self.modelo_id,
            dispositivo="api_gemini",
            modo=modo_norm,
            blocos_vocais=len(blocos),
        )

    def liberar(self) -> None:
        pass
