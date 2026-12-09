"""Busca online de letras via LRCLIB com filtro anti-falso-positivo."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import requests

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
USER_AGENT = "extrator-letras-ia/0.1 (local personal music library tool)"

TERMOS_COMENTARIO = ("commentary", "interview", "spoken word", "track by track")


@dataclass
class ResultadoOnline:
    fonte: str
    url: str
    lrclib_id: int | None
    artista: str
    titulo: str
    album: str
    duracao_seg: float | None
    letra_plana: str
    letra_sincronizada: str
    instrumental: bool
    pontuacao: float


def _normalizar_texto(texto: str) -> str:
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFKD", texto or "") if not unicodedata.combining(c)
    )
    limpo = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", sem_acento)
    limpo = re.sub(r"[^a-z0-9]+", " ", limpo.lower()).strip()
    return limpo


def _similaridade(a: str, b: str) -> float:
    na, nb = _normalizar_texto(a), _normalizar_texto(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _eh_comentario(texto: str) -> bool:
    baixo = (texto or "").lower()
    return any(t in baixo for t in TERMOS_COMENTARIO)


def escolher_melhor_candidato_lrclib(
    candidatos: list[dict[str, Any]],
    artista: str,
    titulo: str,
    duracao_seg: float | None = None,
    tolerancia_duracao_seg: float = 15.0,
    pontuacao_minima: float = 0.65,
) -> ResultadoOnline | None:
    """Filtra falsos positivos (Commentary, remixes com duração divergente) e ranqueia."""
    quer_comentario = _eh_comentario(titulo)
    melhor: ResultadoOnline | None = None

    for item in candidatos:
        nome_cand = str(item.get("trackName") or item.get("name") or "")
        artista_cand = str(item.get("artistName") or "")
        album_cand = str(item.get("albumName") or "")

        if not quer_comentario and (
            _eh_comentario(nome_cand) or _eh_comentario(album_cand)
        ):
            continue

        plana = str(item.get("plainLyrics") or "").strip()
        synced = str(item.get("syncedLyrics") or "").strip()
        instrumental = bool(item.get("instrumental"))

        if not plana and not synced and not instrumental:
            continue

        dur_cand_raw = item.get("duration")
        dur_cand = float(dur_cand_raw) if dur_cand_raw is not None else None
        if duracao_seg is not None and dur_cand is not None:
            if abs(duracao_seg - dur_cand) > tolerancia_duracao_seg:
                continue

        sim_titulo = _similaridade(titulo, nome_cand)
        sim_artista = _similaridade(artista, artista_cand) if artista else sim_titulo
        score = 0.55 * sim_titulo + 0.45 * sim_artista

        if duracao_seg is not None and dur_cand is not None:
            diff = abs(duracao_seg - dur_cand)
            score += max(0.0, 0.10 * (1.0 - diff / max(tolerancia_duracao_seg, 1.0)))

        if score < pontuacao_minima:
            continue

        lid = item.get("id")
        cand = ResultadoOnline(
            fonte="lrclib",
            url=f"https://lrclib.net/api/get/{lid}" if lid is not None else LRCLIB_SEARCH_URL,
            lrclib_id=int(lid) if lid is not None else None,
            artista=artista_cand,
            titulo=nome_cand,
            album=album_cand,
            duracao_seg=dur_cand,
            letra_plana=plana,
            letra_sincronizada=synced,
            instrumental=instrumental,
            pontuacao=round(score, 4),
        )
        if melhor is None or cand.pontuacao > melhor.pontuacao:
            melhor = cand

    return melhor


def buscar_lrclib(
    artista: str,
    titulo: str,
    duracao_seg: float | None = None,
    tolerancia_duracao_seg: float = 15.0,
    timeout: float = 12.0,
    session: requests.Session | None = None,
) -> ResultadoOnline | None:
    """Consulta a API pública do LRCLIB para uma faixa e retorna o melhor match válido."""
    http = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}
    params: dict[str, str] = {}
    if titulo:
        params["track_name"] = titulo
    if artista:
        params["artist_name"] = artista
    if not params:
        return None

    resp = http.get(LRCLIB_SEARCH_URL, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    dados = resp.json()
    if not isinstance(dados, list):
        return None

    return escolher_melhor_candidato_lrclib(
        dados,
        artista=artista,
        titulo=titulo,
        duracao_seg=duracao_seg,
        tolerancia_duracao_seg=tolerancia_duracao_seg,
    )
