"""Testes da política sem modelos Meta e do pré-processamento/formatação Qwen3-ASR."""

from __future__ import annotations

import unittest

import numpy as np

from extrator_letras.config import (
    normalizar_idioma_qwen,
    resolver_modelo_asr,
    resolver_modelo_dereverb,
    resolver_modelo_separacao,
)
from extrator_letras.transcricao import (
    compactar_audio_vocal,
    formatar_letra_em_versos,
    formatar_timestamp_lrc,
    segmentar_blocos_vocais,
)


class TestPoliticaSemMeta(unittest.TestCase):
    def test_bloqueia_demucs_e_outros_meta(self) -> None:
        for proibido in ("demucs", "htdemucs_ft", "HTDemucs", "llama-3", "wav2vec2"):
            with self.assertRaises(ValueError):
                resolver_modelo_separacao(proibido)

        with self.assertRaises(ValueError):
            resolver_modelo_dereverb("demucs_dereverb")

        with self.assertRaises(ValueError):
            resolver_modelo_asr("seamless-m4t")

    def test_aceita_modelos_permitidos(self) -> None:
        self.assertEqual(
            resolver_modelo_separacao("bs_roformer"),
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        )
        self.assertEqual(
            resolver_modelo_dereverb("uvr_deecho_dereverb"),
            "UVR-DeEcho-DeReverb.pth",
        )
        self.assertEqual(resolver_modelo_asr("qwen3-asr-1.7b"), "Qwen/Qwen3-ASR-1.7B")
        self.assertEqual(resolver_modelo_asr("qwen3-asr-0.6b"), "Qwen/Qwen3-ASR-0.6B")

    def test_normalizar_idioma_qwen(self) -> None:
        self.assertIsNone(normalizar_idioma_qwen(None))
        self.assertEqual(normalizar_idioma_qwen("en"), "English")
        self.assertEqual(normalizar_idioma_qwen("pt"), "Portuguese")
        self.assertEqual(normalizar_idioma_qwen("Russian"), "Russian")


class TestPreprocessamentoEFormatacao(unittest.TestCase):
    def test_formatar_letra_em_versos(self) -> None:
        bruto = "Take me down, sister, from the sky. Be my friend, brother! Help me find?"
        self.assertEqual(
            formatar_letra_em_versos(bruto),
            "Take me down, sister, from the sky.\nBe my friend, brother!\nHelp me find?",
        )

    def test_formatar_timestamp_lrc(self) -> None:
        self.assertEqual(formatar_timestamp_lrc(0.0), "[00:00.00]")
        self.assertEqual(formatar_timestamp_lrc(65.42), "[01:05.42]")

    def test_segmentar_e_compactar_blocos_vocais(self) -> None:
        sr = 16000
        # 20s silêncio + 10s voz + 15s silêncio + 8s voz + 5s silêncio (total 58s)
        audio = np.zeros(58 * sr, dtype=np.float32)
        t1 = np.linspace(0, 10, 10 * sr, dtype=np.float32)
        audio[20 * sr : 30 * sr] = 0.2 * np.sin(2 * np.pi * 300 * t1)
        t2 = np.linspace(0, 8, 8 * sr, dtype=np.float32)
        audio[45 * sr : 53 * sr] = 0.2 * np.sin(2 * np.pi * 300 * t2)

        blocos = segmentar_blocos_vocais(audio, sr=sr)
        self.assertEqual(len(blocos), 2)
        self.assertGreaterEqual(blocos[0][0], 19.0)
        self.assertLessEqual(blocos[0][1], 31.0)
        self.assertGreaterEqual(blocos[1][0], 44.0)
        self.assertLessEqual(blocos[1][1], 54.0)

        compacto = compactar_audio_vocal(audio, blocos, sr=sr, silencio_entre_blocos_seg=1.0)
        dur_compacto = len(compacto) / sr
        self.assertLess(dur_compacto, 22.0)
        self.assertGreater(dur_compacto, 18.0)


if __name__ == "__main__":
    unittest.main()
