"""Testes unitários do backend opcional Gemini (sem chamadas reais de rede)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from extrator_letras.transcricao_gemini import (
    TranscritorGemini,
    carregar_config_gemini,
    parsear_resposta_gemini,
)


class TestTranscricaoGemini(unittest.TestCase):
    def test_carregar_config_do_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text(
                "GEMINI_MODEL=gemini-4-hydrogen\nAPI_KEY_1=chave_a\nAPI_KEY_2=chave_b\n",
                encoding="utf-8",
            )
            modelo, chaves = carregar_config_gemini(env_path=env)
            self.assertEqual(modelo, "gemini-4-hydrogen")
            self.assertEqual(chaves, ["chave_a", "chave_b"])

            modelo2, _ = carregar_config_gemini(env_path=env, modelo_override="gemini-custom")
            self.assertEqual(modelo2, "gemini-custom")

    def test_parsear_resposta_json_e_markdown(self) -> None:
        raw = '```json\n{"idioma": "English", "letra": "Line 1\\nLine 2"}\n```'
        idioma, letra = parsear_resposta_gemini(raw)
        self.assertEqual(idioma, "English")
        self.assertEqual(letra, "Line 1\nLine 2")

        idioma2, letra2 = parsear_resposta_gemini("Just plain lyrics\nSecond line")
        self.assertEqual(idioma2, "")
        self.assertEqual(letra2, "Just plain lyrics\nSecond line")

    def test_transcrever_mockado_sem_chamada_rede(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("GEMINI_MODEL=gemini-4-hydrogen\nAPI_KEY_1=fake_key\n", encoding="utf-8")
            fake_audio = Path(tmp) / "vocal.flac"
            fake_audio.write_bytes(b"")

            sr = 16000
            t = np.linspace(0, 4, 4 * sr, dtype=np.float32)
            sinal = 0.2 * np.sin(2 * np.pi * 300 * t)

            transcritor = TranscritorGemini(env_path=env)
            with (
                patch("extrator_letras.transcricao_gemini.carregar_audio_mono_16k", return_value=sinal),
                patch("extrator_letras.transcricao_gemini.codificar_mp3_mono_bytes", return_value=b"ID3fake"),
                patch.object(
                    transcritor,
                    "_chamar_api",
                    return_value='{"idioma": "English", "letra": "Take me down, sister\\nFrom the sky"}',
                ),
            ):
                res = transcritor.transcrever(fake_audio, artista="Stonefield", titulo="Sister")
                self.assertFalse(res.sugestao_instrumental)
                self.assertEqual(res.idioma, "English")
                self.assertEqual(res.modelo, "gemini-4-hydrogen")
                self.assertEqual(res.texto, "Take me down, sister\nFrom the sky")
                self.assertEqual(len(res.segmentos), 2)


if __name__ == "__main__":
    unittest.main()
