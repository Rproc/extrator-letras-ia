"""Auditoria de letras e coleta de faixas (pasta ou arquivo de lista)."""

from __future__ import annotations

import csv
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import mutagen
import mutagen.apev2 as mape
import mutagen.id3 as mid3
import mutagen.mp4 as m4

from .config import CHAVES_LETRA_GENERICAS, DESCS_TXXX_LETRA, EXTENSOES_AUDIO


@dataclass
class InfoFaixa:
    caminho: Path
    relativo: str
    estado_letra: str  # "com", "vazia", "sem", "erro"
    detalhe_letra: str
    artista: str = ""
    titulo: str = ""
    album: str = ""
    duracao_seg: float | None = None
    tem_id3v1: bool = False
    versao_id3v2: str = ""
    tem_apev2: bool = False


def _flatten(valores) -> list[str]:
    out: list[str] = []
    if valores is None:
        return out
    if isinstance(valores, (list, tuple)):
        for v in valores:
            out.extend(_flatten(v))
    elif hasattr(valores, "value"):
        out.extend(_flatten(valores.value))
    else:
        s = str(valores)
        if s:
            out.append(s)
    return out


def estado_da_letra(audio_file) -> tuple[str, str]:
    """Classifica a presença de letra na faixa em {'com', 'vazia', 'sem'}."""
    tags = getattr(audio_file, "tags", None)
    if tags is None:
        return "sem", ""

    if isinstance(tags, mid3.ID3):
        textos: list[str] = []
        for fr in tags.getall("USLT"):
            textos.append(fr.text or "")
        for fr in tags.getall("TXXX"):
            desc = (getattr(fr, "desc", "") or "").strip().lower()
            if desc in DESCS_TXXX_LETRA:
                textos.extend(_flatten([fr.text]))
        if tags.getall("SYLT"):
            return "com", "SYLT (sincronizada)"
        if any(t.strip() for t in textos):
            return "com", "USLT/TXXX"
        if textos:
            return "vazia", "USLT/TXXX existe, porém em branco"
        return "sem", ""

    if isinstance(tags, m4.MP4Tags):
        v = tags.get("\xa9lyr")
        if v:
            if any(isinstance(x, str) and x.strip() for x in v):
                return "com", "©lyr"
            return "vazia", "©lyr existe, porém em branco"
        return "sem", ""

    textos = []
    onde = ""
    for k in tags.keys():
        if str(k).lower() in CHAVES_LETRA_GENERICAS:
            textos.extend(_flatten(tags[k]))
            onde = str(k)
    if textos:
        if any(t.strip() for t in textos):
            return "com", onde or "tag de letra"
        return "vazia", f"{onde or 'tag de letra'} existe, porém em branco"
    return "sem", ""


def detectar_rodapes_mp3(caminho: Path) -> tuple[bool, bool]:
    """Verifica diretamente nos bytes/APEv2 se o MP3 possui rodapé ID3v1 e/ou APEv2."""
    tem_v1 = False
    tem_ape = False
    try:
        tamanho = caminho.stat().st_size
        if tamanho >= 128:
            with caminho.open("rb") as fh:
                fh.seek(-128, os.SEEK_END)
                tem_v1 = fh.read(3) == b"TAG"
    except OSError:
        pass

    try:
        ape = mape.APEv2(str(caminho))
        tem_ape = len(ape.keys()) > 0
    except Exception:
        tem_ape = False

    return tem_v1, tem_ape


def extrair_artista_titulo_do_nome(caminho: Path) -> tuple[str, str]:
    """Faz parse de 'Artista - Faixa.mp3' como fallback quando faltam tags."""
    stem = caminho.stem.strip()
    if " - " in stem:
        artista, titulo = stem.split(" - ", 1)
        return artista.strip(), titulo.strip()
    return "", stem


def _primeiro_texto_id3(tags: mid3.ID3, frame: str) -> str:
    fr = tags.get(frame)
    if fr is None:
        return ""
    vals = getattr(fr, "text", None)
    if isinstance(vals, list) and vals:
        return str(vals[0]).strip()
    return str(vals or "").strip()


def inspecionar_faixa(caminho: Path, raiz_base: Path | None = None) -> InfoFaixa:
    """Lê metadados, presença de letra e versões de tags de uma faixa."""
    rel = os.path.relpath(caminho, raiz_base) if raiz_base else caminho.name
    artista_nome, titulo_nome = extrair_artista_titulo_do_nome(caminho)

    try:
        audio = mutagen.File(str(caminho))
    except Exception as exc:
        return InfoFaixa(
            caminho=caminho,
            relativo=rel,
            estado_letra="erro",
            detalhe_letra=repr(exc),
            artista=artista_nome,
            titulo=titulo_nome,
        )

    if audio is None:
        return InfoFaixa(
            caminho=caminho,
            relativo=rel,
            estado_letra="erro",
            detalhe_letra="formato não reconhecido",
            artista=artista_nome,
            titulo=titulo_nome,
        )

    estado, onde = estado_da_letra(audio)
    duracao = getattr(getattr(audio, "info", None), "length", None)

    artista = artista_nome
    titulo = titulo_nome
    album = ""
    versao_v2 = ""
    tem_v1 = False
    tem_ape = False

    tags = getattr(audio, "tags", None)
    if isinstance(tags, mid3.ID3):
        artista = _primeiro_texto_id3(tags, "TPE1") or artista
        titulo = _primeiro_texto_id3(tags, "TIT2") or titulo
        album = _primeiro_texto_id3(tags, "TALB")
        ver = getattr(tags, "version", None)
        if ver:
            versao_v2 = "ID3v" + ".".join(str(x) for x in ver)
    elif tags is not None:
        for campo_dst, chaves in (
            ("artista", ("artist", "ARTIST", "\xa9ART")),
            ("titulo", ("title", "TITLE", "\xa9nam")),
            ("album", ("album", "ALBUM", "\xa9alb")),
        ):
            for k in chaves:
                if k in tags:
                    vals = _flatten(tags[k])
                    if vals and vals[0].strip():
                        if campo_dst == "artista":
                            artista = vals[0].strip()
                        elif campo_dst == "titulo":
                            titulo = vals[0].strip()
                        else:
                            album = vals[0].strip()
                        break

    if caminho.suffix.lower() == ".mp3":
        tem_v1, tem_ape = detectar_rodapes_mp3(caminho)
        if estado == "sem" and tem_ape:
            try:
                ape = mape.APEv2(str(caminho))
                for k in ape.keys():
                    if str(k).lower() in CHAVES_LETRA_GENERICAS:
                        vals = _flatten(ape[k])
                        if any(v.strip() for v in vals):
                            estado, onde = "com", f"APEv2:{k}"
                        else:
                            estado, onde = "vazia", f"APEv2:{k} vazia"
                        break
            except Exception:
                pass

    return InfoFaixa(
        caminho=caminho,
        relativo=rel,
        estado_letra=estado,
        detalhe_letra=onde,
        artista=artista,
        titulo=titulo,
        album=album,
        duracao_seg=float(duracao) if duracao is not None else None,
        tem_id3v1=tem_v1,
        versao_id3v2=versao_v2,
        tem_apev2=tem_ape,
    )


def coletar_arquivos_audio(
    alvo: Path,
    raiz_lista: Path | None = None,
) -> tuple[list[Path], Path]:
    """Coleta áudios de um único arquivo, de uma pasta recursiva ou de uma lista .txt/.csv."""
    alvo = alvo.resolve()
    if alvo.is_file() and alvo.suffix.lower() in EXTENSOES_AUDIO:
        return [alvo], alvo.parent

    if alvo.is_file() and alvo.suffix.lower() in {".txt", ".csv"}:
        return carregar_lista_arquivos(alvo, raiz_lista=raiz_lista)

    if not alvo.is_dir():
        raise FileNotFoundError(f"Caminho não encontrado: {alvo}")

    encontrados: list[Path] = []
    for raiz, _, nomes in os.walk(alvo):
        for nome in nomes:
            p = Path(raiz) / nome
            if p.suffix.lower() in EXTENSOES_AUDIO:
                encontrados.append(p)
    encontrados.sort(key=lambda p: str(p).lower())
    return encontrados, alvo


def carregar_lista_arquivos(
    arquivo_lista: Path,
    raiz_lista: Path | None = None,
) -> tuple[list[Path], Path]:
    """Lê caminhos de músicas de um .txt (como musicas_sem_letra.txt) ou .csv (;)."""
    base = (raiz_lista or arquivo_lista.parent).resolve()
    linhas_brutas: list[str] = []

    if arquivo_lista.suffix.lower() == ".csv":
        with arquivo_lista.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh, delimiter=";")
            for idx, row in enumerate(reader):
                if not row:
                    continue
                val = row[0].strip()
                if idx == 0 and val.lower() in {"arquivo", "file", "caminho", "path"}:
                    continue
                if val:
                    linhas_brutas.append(val)
    else:
        for linha in arquivo_lista.read_text(encoding="utf-8-sig").splitlines():
            limpa = linha.strip()
            if not limpa or limpa.startswith("#"):
                continue
            limpa = re.sub(r"^-\s+", "", limpa)
            linhas_brutas.append(limpa)

    arquivos: list[Path] = []
    for item in linhas_brutas:
        p = Path(item)
        if p.is_absolute() and p.is_file():
            arquivos.append(p.resolve())
            continue
        candidato = (base / p).resolve()
        if candidato.is_file():
            arquivos.append(candidato)
            continue
        # Fallback: tenta apenas pelo nome do arquivo dentro de raiz_lista (útil quando
        # musicas_sem_letra.txt tem prefixo "Music\..." e os arquivos estão em outra pasta).
        apenas_nome = (base / p.name).resolve()
        if apenas_nome.is_file():
            arquivos.append(apenas_nome)
            continue
        raise FileNotFoundError(
            f"Arquivo listado não encontrado: '{item}' (tentado em '{candidato}' e '{apenas_nome}')"
        )

    return arquivos, base


def auditar_alvo(
    alvo: Path,
    raiz_lista: Path | None = None,
    progresso: bool = True,
) -> tuple[list[InfoFaixa], Path]:
    """Executa a auditoria completa sobre um arquivo, pasta ou lista."""
    arquivos, base = coletar_arquivos_audio(alvo, raiz_lista=raiz_lista)
    iterador: Iterable[Path] = arquivos
    if progresso and len(arquivos) > 5:
        try:
            from tqdm import tqdm

            iterador = tqdm(arquivos, unit="faixa", desc="Auditando tags", ncols=80)
        except ImportError:
            pass

    registros = [inspecionar_faixa(arq, raiz_base=base) for arq in iterador]
    return registros, base


def salvar_relatorio_auditoria(
    registros: list[InfoFaixa],
    base: Path,
    pasta_saida: Path,
) -> tuple[Path, Path]:
    """Salva relatório TXT e CSV (;) no mesmo padrão de auditoria_letras.py."""
    pasta_saida.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    rel_path = pasta_saida / f"relatorio_letras_{ts}.txt"
    csv_path = pasta_saida / f"sem_letras_{ts}.csv"

    com = [r for r in registros if r.estado_letra == "com"]
    vazias = [r for r in registros if r.estado_letra == "vazia"]
    sem = [r for r in registros if r.estado_letra == "sem"]
    erros = [r for r in registros if r.estado_letra == "erro"]
    fontes = Counter(r.detalhe_letra for r in com)

    linhas = [
        "=" * 72,
        "AUDITORIA DE LETRAS — " + datetime.now().strftime("%d/%m/%Y %H:%M"),
        "=" * 72,
        f"Base          : {base}",
        f"Faixas lidas  : {len(registros)} | com erro: {len(erros)}",
        f"COM letra     : {len(com)}"
        + (f" ({', '.join(f'{k}: {v}' for k, v in fontes.most_common())})" if fontes else ""),
        f"Tag VAZIA     : {len(vazias)}",
        f"SEM letra     : {len(sem)} ({100.0 * len(sem) / max(len(registros), 1):.1f}%)",
        "",
        f"--- TAG VAZIA ({len(vazias)}) ---",
        *[f"  - {r.relativo}  << {r.detalhe_letra}" for r in vazias],
        "",
        f"--- SEM LETRA ({len(sem)}) ---",
        *[
            f"  - {r.relativo}  [{r.versao_id3v2 or 'sem ID3v2'}"
            f"{' | ID3v1' if r.tem_id3v1 else ''}"
            f"{' | APEv2' if r.tem_apev2 else ''}]"
            for r in sem
        ],
        "",
    ]
    if erros:
        linhas.append(f"--- ERROS DE LEITURA ({len(erros)}) ---")
        linhas.extend(f"  - {r.relativo}  << {r.detalhe_letra}" for r in erros)
        linhas.append("")

    rel_path.write_text("\n".join(linhas) + "\n", encoding="utf-8-sig")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";", quoting=csv.QUOTE_ALL)
        w.writerow(["arquivo", "motivo", "versao_id3v2", "tem_id3v1", "tem_apev2"])
        for r in vazias:
            w.writerow([r.relativo, "tag vazia", r.versao_id3v2, r.tem_id3v1, r.tem_apev2])
        for r in sem:
            w.writerow([r.relativo, "sem tag de letra", r.versao_id3v2, r.tem_id3v1, r.tem_apev2])
        for r in erros:
            w.writerow([r.relativo, f"erro: {r.detalhe_letra}", "", "", ""])

    return rel_path, csv_path
