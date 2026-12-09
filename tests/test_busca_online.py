"""Testes do filtro de candidatos do LRCLIB."""

from __future__ import annotations

import unittest

from extrator_letras.busca_online import escolher_melhor_candidato_lrclib


class TestBuscaOnline(unittest.TestCase):
    def test_filtra_commentary_e_duracao_divergente(self) -> None:
        candidatos = [
            {
                "id": 1,
                "trackName": "New Beginning (Commentary)",
                "artistName": "WhoMadeWho",
                "albumName": "Dreams Commentary",
                "duration": 310,
                "plainLyrics": "This track is about...",
            },
            {
                "id": 2,
                "trackName": "New Beginning (Extended Club Mix)",
                "artistName": "WhoMadeWho",
                "albumName": "Remixes",
                "duration": 490,
                "plainLyrics": "Wrong duration remix",
            },
            {
                "id": 3,
                "trackName": "New Beginning",
                "artistName": "WhoMadeWho",
                "albumName": "Dreams",
                "duration": 312,
                "plainLyrics": "A brand new beginning\nStarts tonight",
                "syncedLyrics": "[00:10.00] A brand new beginning",
            },
        ]

        melhor = escolher_melhor_candidato_lrclib(
            candidatos,
            artista="WhoMadeWho",
            titulo="New Beginning",
            duracao_seg=310.0,
            tolerancia_duracao_seg=15.0,
        )
        self.assertIsNotNone(melhor)
        assert melhor is not None
        self.assertEqual(melhor.lrclib_id, 3)
        self.assertEqual(melhor.url, "https://lrclib.net/api/get/3")
        self.assertIn("A brand new beginning", melhor.letra_plana)


if __name__ == "__main__":
    unittest.main()
