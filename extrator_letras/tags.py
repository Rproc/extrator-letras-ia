"""Leitura e gravação segura de letras via kid3-cli (preservando ID3v1.1 e versão do Kid3)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .auditoria import inspecionar_faixa
from .config import localizar_kid3_cli


@dataclass
class ResultadoGravacao:
    arquivo: Path
    simulado: bool
    sucesso: bool
    mensagem: str
    tags_antes: dict[str, object]
    tags_depois: dict[str, object] | None = None
    backup_path: Path | None = None


def escapar_valor_kid3(texto: str) -> str:
    """Escapa barras e aspas duplas preservando quebras de linha literais para kid3-cli."""
    normalizado = texto.replace("\r\n", "\n").replace("\r", "\n")
    return normalizado.replace("\\", "\\\\").replace('"', '\\"')


def _executar_kid3(kid3_exe: Path, comandos: list[str], arquivo: Path) -> subprocess.CompletedProcess[str]:
    args: list[str] = [str(kid3_exe)]
    for cmd in comandos:
        args.extend(["-c", cmd])
    args.append(str(arquivo))
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def ler_letra_kid3(
    arquivo: Path,
    tag_numero: int = 2,
    kid3_exe: Path | None = None,
) -> str:
    """Lê o campo lyrics de uma tag específica via kid3-cli."""
    exe = localizar_kid3_cli(kid3_exe)
    if exe is None:
        raise FileNotFoundError("kid3-cli não encontrado. Instale o Kid3 ou defina KID3_CLI.")
    res = _executar_kid3(exe, [f"get lyrics {tag_numero}"], arquivo)
    if res.returncode != 0:
        raise RuntimeError(f"kid3-cli falhou ao ler lyrics ({res.returncode}): {res.stderr.strip()}")
    return res.stdout.replace("\r\n", "\n").rstrip("\n")


def _snapshot_tags(arquivo: Path) -> dict[str, object]:
    info = inspecionar_faixa(arquivo)
    return {
        "estado_letra": info.estado_letra,
        "detalhe_letra": info.detalhe_letra,
        "artista": info.artista,
        "titulo": info.titulo,
        "album": info.album,
        "tem_id3v1": info.tem_id3v1,
        "versao_id3v2": info.versao_id3v2,
        "tem_apev2": info.tem_apev2,
        "tamanho_bytes": arquivo.stat().st_size if arquivo.is_file() else 0,
    }


def gravar_letra_kid3(
    arquivo: Path,
    letra: str,
    simular: bool = False,
    sobrescrever_existente: bool = False,
    converter_id3v24: bool = False,
    sincronizar_ape_se_existir: bool = True,
    backup_dir: Path | None = None,
    kid3_exe: Path | None = None,
) -> ResultadoGravacao:
    """Grava a letra usando kid3-cli na versão configurada do Kid3, preservando ID3v1.1.

    Regras de segurança:
    - Por padrão mantém a versão ID3v2 do Kid3 (use `converter_id3v24=True` para forçar `to24`).
    - Se a faixa já possuir Tag 3 (APEv2), atualiza também o campo `lyrics` na Tag 3.
    - Nunca apaga a Tag 1 (ID3v1.1) e valida após a gravação que ID3v1.1 + lyrics estão íntegras.
    """
    arquivo = arquivo.resolve()
    if not arquivo.is_file():
        raise FileNotFoundError(f"Arquivo de áudio não encontrado: {arquivo}")

    letra_limpa = letra.replace("\r\n", "\n").strip()
    if not letra_limpa:
        raise ValueError("Texto da letra está vazio; nada a gravar.")

    exe = localizar_kid3_cli(kid3_exe)
    if exe is None:
        raise FileNotFoundError("kid3-cli não encontrado. Instale o Kid3 ou informe --kid3.")

    antes = _snapshot_tags(arquivo)
    if antes["estado_letra"] == "com" and not sobrescrever_existente:
        return ResultadoGravacao(
            arquivo=arquivo,
            simulado=simular,
            sucesso=False,
            mensagem="Faixa já possui letra (use --sobrescrever para substituir).",
            tags_antes=antes,
        )

    if simular:
        return ResultadoGravacao(
            arquivo=arquivo,
            simulado=True,
            sucesso=True,
            mensagem=f"[SIMULAÇÃO] Gravaria {len(letra_limpa)} chars via kid3-cli.",
            tags_antes=antes,
        )

    backup_path: Path | None = None
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / arquivo.name
        if not backup_path.exists():
            shutil.copy2(arquivo, backup_path)

    escapado = escapar_valor_kid3(letra_limpa)
    comandos: list[str] = []
    if converter_id3v24:
        comandos.append("to24")
    comandos.append(f'set lyrics "{escapado}" 2')
    if sincronizar_ape_se_existir and antes["tem_apev2"]:
        comandos.append(f'set lyrics "{escapado}" 3')
    comandos.append("save")

    res = _executar_kid3(exe, comandos, arquivo)
    if res.returncode != 0:
        return ResultadoGravacao(
            arquivo=arquivo,
            simulado=False,
            sucesso=False,
            mensagem=f"kid3-cli retornou erro {res.returncode}: {res.stderr.strip() or res.stdout.strip()}",
            tags_antes=antes,
            backup_path=backup_path,
        )

    depois = _snapshot_tags(arquivo)
    lido_volta = ler_letra_kid3(arquivo, tag_numero=2, kid3_exe=exe)

    # Pós-verificação rigorosa
    erros_validacao: list[str] = []
    if antes["tem_id3v1"] and not depois["tem_id3v1"]:
        erros_validacao.append("ID3v1.1 foi perdida após a gravação!")
    if lido_volta != letra_limpa:
        erros_validacao.append("Letra lida de volta diverge da letra gravada!")
    if depois["estado_letra"] != "com":
        erros_validacao.append(f"Auditoria não detectou letra após gravação (estado={depois['estado_letra']}).")

    if erros_validacao:
        return ResultadoGravacao(
            arquivo=arquivo,
            simulado=False,
            sucesso=False,
            mensagem="Falha na pós-verificação: " + " | ".join(erros_validacao),
            tags_antes=antes,
            tags_depois=depois,
            backup_path=backup_path,
        )

    return ResultadoGravacao(
        arquivo=arquivo,
        simulado=False,
        sucesso=True,
        mensagem=(
            f"Gravado OK ({len(letra_limpa)} chars | "
            f"{depois['versao_id3v2'] or 'tag2'}"
            f"{' + ID3v1.1 preservada' if depois['tem_id3v1'] else ''}"
            f"{' + APEv2 sincronizada' if depois['tem_apev2'] else ''})."
        ),
        tags_antes=antes,
        tags_depois=depois,
        backup_path=backup_path,
    )
