"""Testes da política sem modelos Meta e dos filtros anti-alucinação do Whisper."""

from __future__ import annotations

import unittest

from extrator_letras.config import resolver_modelo_separacao, resolver_modelo_whisper
from extrator_letras.transcricao import (
    SegmentoLetra,
    filtrar_segmentos,
    formatar_timestamp_lrc,
    montar_texto_e_lrc,
)


class TestPoliticaSemMeta(unittest.TestCase):
    def test_bloqueia_demucs_e_outros_meta(self) -> None:
        for proibido in ("demucs", "htdemucs_ft", "HTDemucs", "llama-3", "wav2vec2"):
            with self.assertRaises(ValueError):
                resolver_modelo_separacao(proibido)

        with self.assertRaises(ValueError):
            resolver_modelo_whisper("seamless-m4t")

    def test_aceita_modelos_permitidos(self) -> None:
        self.assertEqual(
            resolver_modelo_separacao("bs_roformer"),
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        )
        self.assertEqual(
            resolver_modelo_separacao("mel_band_roformer"),
            "vocals_mel_band_roformer.ckpt",
        )
        self.assertEqual(resolver_modelo_whisper("large-v3"), "large-v3")
        self.assertEqual(resolver_modelo_whisper("large-v3-turbo"), "large-v3-turbo")


class TestFiltrosTranscricao(unittest.TestCase):
    def test_remove_alucinacoes_e_loops(self) -> None:
        brutos = [
            SegmentoLetra(0.0, 2.0, "Thank you for watching."),
            SegmentoLetra(2.5, 4.0, "♪"),
            SegmentoLetra(5.0, 8.0, "Into the golden void"),
            SegmentoLetra(8.5, 11.0, "Running through the night"),
            # Loop patológico (>4 repetições consecutivas)
            SegmentoLetra(12.0, 13.0, "yeah"),
            SegmentoLetra(13.0, 14.0, "yeah"),
            SegmentoLetra(14.0, 15.0, "yeah"),
            SegmentoLetra(15.0, 16.0, "yeah"),
            SegmentoLetra(16.0, 17.0, "yeah"),
            SegmentoLetra(17.0, 18.0, "yeah"),
            # Baixa confiança + alta prob de não-fala
            SegmentoLetra(20.0, 22.0, "mumble noise", avg_logprob=-1.2, no_speech_prob=0.85),
            # Nova estrofe após pausa longa
            SegmentoLetra(30.0, 33.5, "Wake up before the dawn"),
        ]
        filtrados = filtrar_segmentos(brutos, max_repeticoes_consecutivas=4)
        textos = [s.texto for s in filtrados]
        self.assertEqual(
            textos,
            [
                "Into the golden void",
                "Running through the night",
                "yeah",
                "yeah",
                "yeah",
                "yeah",
                "Wake up before the dawn",
            ],
        )

        txt, lrc = montar_texto_e_lrc(filtrados, pausa_estrofe_seg=4.0)
        self.assertIn("yeah\n\nWake up before the dawn", txt)
        self.assertIn("[00:05.00] Into the golden void", lrc)
        self.assertIn("[00:30.00] Wake up before the dawn", lrc)

    def test_formatar_timestamp_lrc(self) -> None:
        self.assertEqual(formatar_timestamp_lrc(0.0), "[00:00.00]")
        self.assertEqual(formatar_timestamp_lrc(65.42), "[01:05.42]")


if __name__ == "__main__":
    unittest.main()
