#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI do Extrator de Letras por IA (BS-RoFormer + De-Reverb + Qwen3-ASR + kid3-cli)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from extrator_letras.ambiente import diagnosticar_ambiente
from extrator_letras.auditoria import (
    auditar_alvo,
    coletar_arquivos_audio,
    inspecionar_faixa,
    salvar_relatorio_auditoria,
)
from extrator_letras.busca_online import buscar_lrclib
from extrator_letras.config import (
    MARCADOR_INSTRUMENTAL,
    MODELO_ASR_PADRAO,
    MODELO_DEREVERB_PADRAO,
    MODELO_SEPARACAO_PADRAO,
    MODELOS_ASR,
    MODELOS_DEREVERB,
    MODELOS_SEPARACAO,
    PASTA_CACHE_VOCAIS_PADRAO,
    PASTA_MODELOS_PADRAO,
    PASTA_RELATORIOS_PADRAO,
    PASTA_REVISAO_PADRAO,
)
from extrator_letras.revisao import (
    caminhos_revisao,
    listar_itens_revisao,
    marcar_como_gravado,
    salvar_rascunho_revisao,
)
from extrator_letras.tags import gravar_letra_kid3


def _configurar_stdout_utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def cmd_verificar_ambiente(_args: argparse.Namespace) -> int:
    info = diagnosticar_ambiente()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_auditar(args: argparse.Namespace) -> int:
    alvo = Path(args.alvo)
    raiz_lista = Path(args.raiz) if args.raiz else None
    registros, base = auditar_alvo(alvo, raiz_lista=raiz_lista)

    com = [r for r in registros if r.estado_letra == "com"]
    vazias = [r for r in registros if r.estado_letra == "vazia"]
    sem = [r for r in registros if r.estado_letra == "sem"]
    erros = [r for r in registros if r.estado_letra == "erro"]

    print(f"Base          : {base}")
    print(f"Total faixas  : {len(registros)}")
    print(f"COM letra     : {len(com)}")
    print(f"Tag VAZIA     : {len(vazias)}")
    print(f"SEM letra     : {len(sem)}")
    print(f"Erros         : {len(erros)}")

    if sem:
        print("\n--- SEM LETRA ---")
        for r in sem:
            tags_str = " | ".join(
                p for p in [r.versao_id3v2, "ID3v1" if r.tem_id3v1 else "", "APEv2" if r.tem_apev2 else ""] if p
            )
            print(f"  - {r.relativo}  [{tags_str}]")

    if not args.sem_relatorio:
        rel, csv_p = salvar_relatorio_auditoria(registros, base, Path(args.saida))
        print(f"\nRelatório TXT : {rel}")
        print(f"CSV pendentes : {csv_p}")
    return 0


def cmd_buscar(args: argparse.Namespace) -> int:
    alvo = Path(args.alvo)
    raiz_lista = Path(args.raiz) if args.raiz else None
    pasta_revisao = Path(args.revisao)
    arquivos, _ = coletar_arquivos_audio(alvo, raiz_lista=raiz_lista)

    encontrados = 0
    for arq in arquivos:
        info = inspecionar_faixa(arq)
        if not args.incluir_com_letra and info.estado_letra == "com":
            print(f"[PULAR] Já tem letra: {arq.name}")
            continue
        txt_p, _, _ = caminhos_revisao(pasta_revisao, arq)
        if txt_p.exists() and not args.sobrescrever:
            print(f"[PULAR] Já existe rascunho em revisão: {txt_p.name}")
            continue

        print(f"[LRCLIB] Buscando: {info.artista} - {info.titulo} ...", end=" ", flush=True)
        try:
            res = buscar_lrclib(
                artista=info.artista,
                titulo=info.titulo,
                duracao_seg=info.duracao_seg,
                tolerancia_duracao_seg=args.tolerancia_duracao,
            )
        except Exception as exc:
            print(f"ERRO ({exc})")
            continue

        if res is None:
            print("não encontrada")
            continue

        texto = MARCADOR_INSTRUMENTAL if res.instrumental and not res.letra_plana else res.letra_plana
        salvar_rascunho_revisao(
            pasta_revisao=pasta_revisao,
            arquivo_audio=arq,
            texto=texto,
            lrc=res.letra_sincronizada,
            origem="lrclib",
            extras={
                "artista": info.artista,
                "titulo": info.titulo,
                "lrclib_url": res.url,
                "lrclib_score": res.pontuacao,
                "duracao_seg": info.duracao_seg,
            },
            sobrescrever=args.sobrescrever,
        )
        encontrados += 1
        print(f"OK (score={res.pontuacao:.2f} | {res.url})")

    print(f"\nConcluído: {encontrados}/{len(arquivos)} faixas encontradas no LRCLIB e salvas em {pasta_revisao}")
    return 0


def _selecionar_faixas_para_extracao(args: argparse.Namespace) -> list[Path]:
    alvo = Path(args.alvo)
    raiz_lista = Path(args.raiz) if args.raiz else None
    pasta_revisao = Path(args.revisao)
    arquivos, _ = coletar_arquivos_audio(alvo, raiz_lista=raiz_lista)

    selecionadas: list[Path] = []
    for arq in arquivos:
        if not args.incluir_com_letra:
            info = inspecionar_faixa(arq)
            if info.estado_letra == "com":
                print(f"[PULAR] Já possui letra na tag: {arq.name}")
                continue
        txt_p, _, _ = caminhos_revisao(pasta_revisao, arq)
        if txt_p.exists() and not args.sobrescrever:
            print(f"[PULAR] Já possui rascunho em {txt_p.name} (use --sobrescrever para refazer)")
            continue
        selecionadas.append(arq)

    if args.limite and args.limite > 0:
        selecionadas = selecionadas[: args.limite]
    return selecionadas


def cmd_extrair(args: argparse.Namespace) -> int:
    from extrator_letras.separacao import IsoladorVocal, criar_dereverb

    selecionadas = _selecionar_faixas_para_extracao(args)
    if not selecionadas:
        print("Nenhuma faixa pendente para extrair.")
        return 0

    pasta_revisao = Path(args.revisao)
    pasta_modelos = Path(args.modelos)
    pasta_cache = Path(args.cache_vocais)
    usar_dereverb = (not args.sem_separacao) and (not args.sem_dereverb)
    backend = args.transcritor.strip().lower()

    print(f"Faixas na fila     : {len(selecionadas)}")
    print(f"Isolamento vocal   : {'desativado (áudio cru)' if args.sem_separacao else args.modelo_separacao}")
    print(f"De-Reverb / Echo   : {args.modelo_dereverb if usar_dereverb else 'desativado'}")
    if backend == "gemini":
        print(f"Transcritor        : gemini API (modelo={args.modelo_gemini or '.env'}, modo={args.modo})")
    else:
        print(f"Transcritor        : qwen local ({args.modelo_asr}, modo={args.modo}, dispositivo={args.dispositivo})")
    print(f"Pasta de revisão   : {pasta_revisao}")
    print("-" * 72)

    # FASE 1: Isolamento vocal em lote (mantém BS-RoFormer em VRAM uma única vez)
    pares_vocal: list[tuple[Path, Path]] = []
    falhas: list[tuple[str, str]] = []
    if args.sem_separacao:
        pares_vocal = [(arq, arq) for arq in selecionadas]
    else:
        isolador = IsoladorVocal(
            modelo=args.modelo_separacao,
            pasta_modelos=pasta_modelos,
            pasta_cache=pasta_cache,
            formato_saida="FLAC",
        )
        try:
            for idx, arq in enumerate(selecionadas, 1):
                t0 = time.perf_counter()
                print(f"[1/3 Isolamento {idx}/{len(selecionadas)}] {arq.name} ...", flush=True)
                try:
                    stem, do_cache = isolador.separar(arq, forcar=args.forcar_separacao)
                    dt = time.perf_counter() - t0
                    origem_str = "cache" if do_cache else f"{dt:.1f}s"
                    print(f"    -> vocal pronto ({origem_str}): {stem.name}")
                    pares_vocal.append((arq, stem))
                except Exception as exc:
                    print(f"    -> [ERRO Isolamento] {arq.name}: {exc}")
                    falhas.append((arq.name, f"isolamento: {exc}"))
        finally:
            isolador.liberar()

    # FASE 2: De-Reverb / De-Echo nos vocais isolados
    if usar_dereverb and pares_vocal:
        pares_secos: list[tuple[Path, Path]] = []
        dereverb = criar_dereverb(
            modelo=args.modelo_dereverb,
            pasta_modelos=pasta_modelos,
            pasta_cache=pasta_cache,
            formato_saida="FLAC",
        )
        try:
            for idx, (arq, stem) in enumerate(pares_vocal, 1):
                t0 = time.perf_counter()
                print(f"[2/3 De-Reverb {idx}/{len(pares_vocal)}] {arq.name} ...", flush=True)
                try:
                    seco, do_cache = dereverb.separar(stem, forcar=args.forcar_separacao)
                    dt = time.perf_counter() - t0
                    origem_str = "cache" if do_cache else f"{dt:.1f}s"
                    print(f"    -> vocal seco ({origem_str}): {seco.name}")
                    pares_secos.append((arq, seco))
                except Exception as exc:
                    print(f"    -> [ERRO De-Reverb] {arq.name}: {exc}")
                    falhas.append((arq.name, f"dereverb: {exc}"))
        finally:
            dereverb.liberar()
        pares_vocal = pares_secos

    # FASE 3: Transcrição em lote (Qwen3-ASR local OU Gemini API)
    if not pares_vocal:
        print("Nenhuma faixa restou para transcrição.")
        return 1

    if backend == "gemini":
        from extrator_letras.transcricao_gemini import TranscritorGemini

        transcritor = TranscritorGemini(
            modelo=args.modelo_gemini,
            env_path=Path(args.env) if args.env else None,
        )
        origem_tag = "gemini_api"
    else:
        from extrator_letras.transcricao import TranscritorVocal

        transcritor = TranscritorVocal(
            modelo=args.modelo_asr,
            dispositivo=args.dispositivo,
            max_new_tokens=args.max_tokens,
            pasta_modelos=pasta_modelos,
        )
        origem_tag = "qwen3_asr_local"

    try:
        for idx, (arq, stem) in enumerate(pares_vocal, 1):
            t0 = time.perf_counter()
            info = inspecionar_faixa(arq)
            print(f"[3/3 Transcrição {idx}/{len(pares_vocal)}] {arq.name} ...", flush=True)
            try:
                if backend == "gemini":
                    res = transcritor.transcrever(
                        stem,
                        idioma=args.idioma,
                        modo=args.modo,
                        artista=info.artista,
                        titulo=info.titulo,
                    )
                else:
                    res = transcritor.transcrever(
                        stem,
                        idioma=args.idioma,
                        modo=args.modo,
                    )
                dt = time.perf_counter() - t0
                item = salvar_rascunho_revisao(
                    pasta_revisao=pasta_revisao,
                    arquivo_audio=arq,
                    texto=res.texto,
                    lrc=res.lrc,
                    origem=origem_tag,
                    extras={
                        "artista": info.artista,
                        "titulo": info.titulo,
                        "idioma_detectado": res.idioma,
                        "duracao_seg": res.duracao_seg,
                        "duracao_vocal_seg": res.duracao_vocal_seg,
                        "blocos_vocais": res.blocos_vocais,
                        "linhas": len(res.segmentos),
                        "sugestao_instrumental": res.sugestao_instrumental,
                        "modelo_separacao": None if args.sem_separacao else args.modelo_separacao,
                        "modelo_dereverb": args.modelo_dereverb if usar_dereverb else None,
                        "transcritor": backend,
                        "modelo_asr": res.modelo,
                        "modo_asr": res.modo,
                        "dispositivo": res.dispositivo,
                        "stem_vocal": str(stem),
                    },
                    sobrescrever=args.sobrescrever,
                )
                aviso = " [ATENÇÃO: sem voz detectada — confira se há vocal baixo]" if res.sugestao_instrumental else ""
                print(
                    f"    -> {dt:.1f}s | {res.modelo} | idioma={res.idioma or '?'} | {res.blocos_vocais} estrofes "
                    f"| {len(res.segmentos)} linhas | salvo em {item.txt_path.name}{aviso}"
                )
            except Exception as exc:
                print(f"    -> [ERRO Transcrição] {arq.name}: {exc}")
                falhas.append((arq.name, f"transcricao: {exc}"))
    finally:
        transcritor.liberar()

    print("-" * 72)
    if falhas:
        print(f"Atenção: {len(falhas)} faixa(s) falharam:")
        for nome_f, mot in falhas:
            print(f"  - {nome_f}: {mot}")
    print(f"Rascunhos prontos para revisão em: {pasta_revisao.resolve()}")
    print("Revise os .txt e depois rode: python cli.py gravar --simular")
    return 1 if falhas else 0


def cmd_gravar(args: argparse.Namespace) -> int:
    pasta_revisao = Path(args.revisao)
    itens = listar_itens_revisao(pasta_revisao)
    if not itens:
        print(f"Nenhum rascunho encontrado em: {pasta_revisao}")
        return 0

    if args.filtro:
        termo = args.filtro.lower()
        itens = [it for it in itens if termo in it.txt_path.name.lower()]

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    kid3_exe = Path(args.kid3) if args.kid3 else None

    gravados = 0
    pulados = 0
    falhas = 0

    for item in itens:
        if item.meta.get("status") == "gravado" and not args.regravar:
            pulados += 1
            continue

        if args.somente_editados and not item.foi_editado():
            print(f"[PULAR] Ainda não editado manualmente: {item.txt_path.name}")
            pulados += 1
            continue

        letra = item.ler_letra_atual()
        if not letra or letra.upper() in {"[PULAR]", "[PULADO]", "[SKIP]"}:
            print(f"[PULAR] Marcado para pular ou vazio: {item.txt_path.name}")
            pulados += 1
            continue

        res = gravar_letra_kid3(
            arquivo=item.caminho_audio,
            letra=letra,
            simular=args.simular,
            sobrescrever_existente=args.sobrescrever,
            converter_id3v24=args.para_id3v24,
            backup_dir=backup_dir,
            kid3_exe=kid3_exe,
        )
        prefixo = "[SIMULAÇÃO]" if args.simular else ("[OK]" if res.sucesso else "[ERRO]")
        print(f"{prefixo} {item.caminho_audio.name} -> {res.mensagem}")
        if res.sucesso:
            gravados += 1
            if not args.simular:
                marcar_como_gravado(
                    item,
                    detalhe={
                        "mensagem": res.mensagem,
                        "tags_depois": res.tags_depois,
                        "backup": str(res.backup_path) if res.backup_path else None,
                    },
                )
        else:
            falhas += 1

    print(f"\nResumo: gravados={gravados} | pulados={pulados} | falhas={falhas}")
    return 1 if falhas else 0


def construir_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="extrator-letras",
        description="Analisador e extrator local de letras de músicas (BS-RoFormer + De-Reverb + Qwen3-ASR + kid3-cli).",
    )
    sub = ap.add_subparsers(dest="comando", required=True)

    # verificar-ambiente
    p_env = sub.add_parser("verificar-ambiente", help="Diagnostica Python, GPU/CUDA, FFmpeg e kid3-cli.")
    p_env.set_defaults(func=cmd_verificar_ambiente)

    # auditar
    p_aud = sub.add_parser("auditar", help="Audita presença de letras e tags em pasta, arquivo ou lista.")
    p_aud.add_argument("alvo", help="Pasta de músicas, arquivo de áudio ou lista (.txt/.csv).")
    p_aud.add_argument("--raiz", help="Pasta raiz para resolver caminhos relativos da lista.")
    p_aud.add_argument("--saida", default=str(PASTA_RELATORIOS_PADRAO), help="Pasta de saída dos relatórios.")
    p_aud.add_argument("--sem-relatorio", action="store_true", help="Apenas exibe no console sem salvar TXT/CSV.")
    p_aud.set_defaults(func=cmd_auditar)

    # buscar
    p_bus = sub.add_parser("buscar", help="Busca letras no LRCLIB antes de usar IA local.")
    p_bus.add_argument("alvo", help="Pasta de músicas, arquivo de áudio ou lista (.txt/.csv).")
    p_bus.add_argument("--raiz", help="Pasta raiz para resolver caminhos relativos da lista.")
    p_bus.add_argument("--revisao", default=str(PASTA_REVISAO_PADRAO), help="Pasta para salvar rascunhos.")
    p_bus.add_argument("--tolerancia-duracao", type=float, default=15.0, help="Diferença máxima de duração em segundos.")
    p_bus.add_argument("--incluir-com-letra", action="store_true", help="Busca mesmo em faixas que já têm letra.")
    p_bus.add_argument("--sobrescrever", action="store_true", help="Sobrescreve rascunhos já existentes.")
    p_bus.set_defaults(func=cmd_buscar)

    # extrair
    p_ext = sub.add_parser("extrair", help="Isola vocais (BS-RoFormer + De-Reverb) e transcreve via Qwen3-ASR.")
    p_ext.add_argument("alvo", help="Pasta de músicas, arquivo de áudio ou lista (.txt/.csv).")
    p_ext.add_argument("--raiz", help="Pasta raiz para resolver caminhos relativos da lista.")
    p_ext.add_argument("--revisao", default=str(PASTA_REVISAO_PADRAO), help="Pasta de saída dos rascunhos (.txt/.lrc).")
    p_ext.add_argument("--modelos", default=str(PASTA_MODELOS_PADRAO), help="Pasta para cache dos modelos.")
    p_ext.add_argument("--cache-vocais", default=str(PASTA_CACHE_VOCAIS_PADRAO), help="Pasta para cache dos stems vocais.")
    p_ext.add_argument(
        "--modelo-separacao",
        default=MODELO_SEPARACAO_PADRAO,
        help=f"Modelo de separação vocal (sem Meta): {', '.join(MODELOS_SEPARACAO)} ou checkpoint.",
    )
    p_ext.add_argument(
        "--modelo-dereverb",
        default=MODELO_DEREVERB_PADRAO,
        help=f"Modelo de De-Reverb/De-Echo (sem Meta): {', '.join(MODELOS_DEREVERB)}.",
    )
    p_ext.add_argument(
        "--transcritor",
        choices=("qwen", "gemini"),
        default="qwen",
        help="Backend de transcrição: 'qwen' (local via Qwen3-ASR, padrão) ou 'gemini' (API via .env).",
    )
    p_ext.add_argument(
        "--modelo-asr",
        default=MODELO_ASR_PADRAO,
        help=f"Modelo Qwen3-ASR local (sem Meta): {', '.join(MODELOS_ASR)}.",
    )
    p_ext.add_argument(
        "--modelo-gemini",
        default=None,
        help="Sobrescreve GEMINI_MODEL do .env quando --transcritor gemini.",
    )
    p_ext.add_argument(
        "--env",
        default=None,
        help="Caminho alternativo para o arquivo .env com API_KEY_1..50 e GEMINI_MODEL.",
    )
    p_ext.add_argument(
        "--modo",
        choices=("compactado", "blocos", "inteiro"),
        default="compactado",
        help="compactado: comprime solos/intros mantendo contexto inteiro (padrão); blocos: gera .lrc; inteiro: sem cortes.",
    )
    p_ext.add_argument("--dispositivo", choices=("auto", "cuda", "cpu"), default="auto", help="Dispositivo do Qwen3-ASR.")
    p_ext.add_argument("--idioma", default=None, help="Idioma opcional (ex.: en, pt, ru, English). Padrão: detectar automático.")
    p_ext.add_argument("--max-tokens", type=int, default=2048, help="Máximo de tokens gerados por transcrição.")
    p_ext.add_argument("--sem-dereverb", action="store_true", help="Pula a etapa de De-Reverb após isolar o vocal.")
    p_ext.add_argument("--sem-separacao", action="store_true", help="Transcreve áudio direto sem isolar vocal.")
    p_ext.add_argument("--forcar-separacao", action="store_true", help="Ignora cache de vocal isolado e reprocessa.")
    p_ext.add_argument("--incluir-com-letra", action="store_true", help="Processa mesmo faixas que já têm letra na tag.")
    p_ext.add_argument("--sobrescrever", action="store_true", help="Sobrescreve rascunhos existentes na pasta de revisão.")
    p_ext.add_argument("--limite", type=int, default=0, help="Processa no máximo N faixas (0 = todas).")
    p_ext.set_defaults(func=cmd_extrair)

    # gravar
    p_grv = sub.add_parser("gravar", help="Grava letras revisadas nos áudios via kid3-cli (preservando ID3v1.1).")
    p_grv.add_argument("--revisao", default=str(PASTA_REVISAO_PADRAO), help="Pasta com os rascunhos revisados.")
    p_grv.add_argument("--filtro", default=None, help="Filtra por substring no nome do arquivo de revisão.")
    p_grv.add_argument("--simular", action="store_true", help="Dry-run: mostra o que seria gravado sem alterar arquivos.")
    p_grv.add_argument("--sobrescrever", action="store_true", help="Substitui letras caso a faixa já tenha tag de letra.")
    p_grv.add_argument("--regravar", action="store_true", help="Reprocessa itens já marcados como gravados no .meta.json.")
    p_grv.add_argument("--somente-editados", action="store_true", help="Grava apenas .txt que foram editados após a extração.")
    p_grv.add_argument("--para-id3v24", action="store_true", help="Converte Tag 2 para ID3v2.4 (padrão: mantém versão do Kid3).")
    p_grv.add_argument("--backup-dir", default=None, help="Pasta opcional para salvar cópia do MP3 antes de gravar.")
    p_grv.add_argument("--kid3", default=None, help="Caminho explícito para o executável kid3-cli.")
    p_grv.set_defaults(func=cmd_gravar)

    return ap


def main(argv: list[str] | None = None) -> int:
    _configurar_stdout_utf8()
    parser = construir_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
