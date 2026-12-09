"""Diagnóstico de ambiente e configuração de DLLs CUDA no Windows."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import localizar_kid3_cli

_DLL_HANDLES: list[Any] = []


def configurar_dlls_cuda() -> list[str]:
    """Registra pastas de DLLs CUDA da .venv (torch/lib e nvidia/*/bin) no Windows.

    Necessário para que ctranslate2 (faster-whisper) e onnxruntime-gpu encontrem
    cublas64_12.dll / cudnn64_9.dll instalados dentro do ambiente virtual.
    """
    adicionadas: list[str] = []
    if os.name != "nt":
        return adicionadas

    raizes_site = [Path(p) for p in sys.path if "site-packages" in p.lower()]
    candidatos: list[Path] = []
    for sp in raizes_site:
        if not sp.is_dir():
            continue
        candidatos.append(sp / "torch" / "lib")
        nvidia_dir = sp / "nvidia"
        if nvidia_dir.is_dir():
            for sub in nvidia_dir.iterdir():
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    candidatos.append(bin_dir)

    path_atual = os.environ.get("PATH", "")
    path_partes = path_atual.split(os.pathsep) if path_atual else []
    vistos = {os.path.normcase(p) for p in path_partes}

    for pasta in candidatos:
        if not pasta.is_dir():
            continue
        pasta_str = str(pasta)
        norm = os.path.normcase(pasta_str)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(pasta_str))
            except OSError:
                pass
        if norm not in vistos:
            path_partes.insert(0, pasta_str)
            vistos.add(norm)
            adicionadas.append(pasta_str)

    if adicionadas:
        os.environ["PATH"] = os.pathsep.join(path_partes)
    return adicionadas


def _versao_comando(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        saida = (res.stdout or res.stderr or "").strip()
        return saida.splitlines()[0] if saida else f"exit={res.returncode}"
    except Exception:
        return None


def diagnosticar_ambiente() -> dict[str, Any]:
    """Coleta informações completas do ambiente Python, GPU, FFmpeg e Kid3."""
    dlls_cuda = configurar_dlls_cuda()
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "executavel": sys.executable,
        "sistema": platform.platform(),
        "dlls_cuda_registradas": dlls_cuda,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffmpeg_versao": _versao_comando(["ffmpeg", "-version"]) if shutil.which("ffmpeg") else None,
        "kid3_cli": str(localizar_kid3_cli() or ""),
        "pacotes": {},
        "gpu": {},
    }

    for mod in ("mutagen", "requests", "tqdm", "faster_whisper", "ctranslate2", "onnxruntime", "audio_separator", "torch"):
        try:
            m = __import__(mod)
            info["pacotes"][mod] = getattr(m, "__version__", "instalado")
        except Exception as exc:
            info["pacotes"][mod] = f"INDISPONÍVEL ({exc.__class__.__name__}: {exc})"

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        info["gpu"]["torch_cuda_disponivel"] = cuda_ok
        info["gpu"]["torch_cuda_versao"] = getattr(torch.version, "cuda", None)
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu"]["dispositivo"] = props.name
            info["gpu"]["vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu"]["compute_capability"] = f"{props.major}.{props.minor}"
    except Exception as exc:
        info["gpu"]["torch_erro"] = str(exc)

    try:
        import ctranslate2

        info["gpu"]["ctranslate2_cuda_count"] = ctranslate2.get_cuda_device_count()
    except Exception as exc:
        info["gpu"]["ctranslate2_erro"] = str(exc)

    try:
        import onnxruntime as ort

        info["gpu"]["onnx_providers"] = ort.get_available_providers()
    except Exception as exc:
        info["gpu"]["onnx_erro"] = str(exc)

    return info
