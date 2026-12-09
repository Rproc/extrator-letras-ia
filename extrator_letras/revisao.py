"""Gerenciamento da pasta de revisão humana (.txt, .lrc e .meta.json)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def slug_arquivo(caminho_audio: Path) -> str:
    """Gera um nome de arquivo seguro e legível baseado no nome da faixa."""
    limpo = re.sub(r'[<>:"/\\|?*]+', "_", caminho_audio.stem).strip(" .")
    return limpo[:140] or "faixa"


def hash_texto(texto: str) -> str:
    normalizado = texto.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalizado.encode("utf-8")).hexdigest()[:16]


@dataclass
class ItemRevisao:
    txt_path: Path
    lrc_path: Path
    meta_path: Path
    meta: dict[str, Any]

    @property
    def caminho_audio(self) -> Path:
        return Path(self.meta["arquivo_audio"])

    def ler_letra_atual(self) -> str:
        if not self.txt_path.is_file():
            return ""
        return self.txt_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()

    def foi_editado(self) -> bool:
        atual = self.ler_letra_atual()
        return hash_texto(atual) != self.meta.get("hash_inicial", "")


def caminhos_revisao(pasta_revisao: Path, arquivo_audio: Path) -> tuple[Path, Path, Path]:
    base = slug_arquivo(arquivo_audio)
    return (
        pasta_revisao / f"{base}.txt",
        pasta_revisao / f"{base}.lrc",
        pasta_revisao / f"{base}.meta.json",
    )


def salvar_rascunho_revisao(
    pasta_revisao: Path,
    arquivo_audio: Path,
    texto: str,
    lrc: str = "",
    origem: str = "ia_local",
    extras: dict[str, Any] | None = None,
    sobrescrever: bool = False,
) -> ItemRevisao:
    """Grava .txt, .lrc (se houver) e .meta.json para conferência humana."""
    pasta_revisao.mkdir(parents=True, exist_ok=True)
    txt_path, lrc_path, meta_path = caminhos_revisao(pasta_revisao, arquivo_audio)

    if txt_path.exists() and not sobrescrever:
        meta_existente = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        return ItemRevisao(txt_path=txt_path, lrc_path=lrc_path, meta_path=meta_path, meta=meta_existente)

    texto_limpo = texto.replace("\r\n", "\n").strip()
    txt_path.write_text(texto_limpo + ("\n" if texto_limpo else ""), encoding="utf-8")

    if lrc.strip():
        lrc_path.write_text(lrc.replace("\r\n", "\n").strip() + "\n", encoding="utf-8")

    meta: dict[str, Any] = {
        "arquivo_audio": str(arquivo_audio.resolve()),
        "nome_arquivo": arquivo_audio.name,
        "origem": origem,
        "status": "pendente_revisao",
        "criado_em": datetime.now().isoformat(timespec="seconds"),
        "hash_inicial": hash_texto(texto_limpo),
        "caracteres": len(texto_limpo),
    }
    if extras:
        meta.update(extras)

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ItemRevisao(txt_path=txt_path, lrc_path=lrc_path, meta_path=meta_path, meta=meta)


def listar_itens_revisao(pasta_revisao: Path) -> list[ItemRevisao]:
    """Lista todos os rascunhos presentes em `pasta_revisao`."""
    if not pasta_revisao.is_dir():
        return []
    itens: list[ItemRevisao] = []
    for meta_path in sorted(pasta_revisao.glob("*.meta.json"), key=lambda p: p.name.lower()):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        base = meta_path.name[: -len(".meta.json")]
        itens.append(
            ItemRevisao(
                txt_path=pasta_revisao / f"{base}.txt",
                lrc_path=pasta_revisao / f"{base}.lrc",
                meta_path=meta_path,
                meta=meta,
            )
        )
    return itens


def marcar_como_gravado(item: ItemRevisao, detalhe: dict[str, Any] | None = None) -> None:
    """Atualiza o .meta.json após gravação bem-sucedida da tag no áudio."""
    item.meta["status"] = "gravado"
    item.meta["gravado_em"] = datetime.now().isoformat(timespec="seconds")
    item.meta["hash_gravado"] = hash_texto(item.ler_letra_atual())
    if detalhe:
        item.meta["gravacao"] = detalhe
    item.meta_path.write_text(
        json.dumps(item.meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
