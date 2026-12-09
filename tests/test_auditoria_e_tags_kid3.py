"""Testes de auditoria e integração real com kid3-cli em cópia temporária."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from extrator_letras.auditoria import carregar_lista_arquivos, inspecionar_faixa
from extrator_letras.config import localizar_kid3_cli
from extrator_letras.tags import gravar_letra_kid3, ler_letra_kid3

AMOSTRA_REAL = Path(r"C:\Users\Procopio\Music\sem_letras\Stonefield - Sister.mp3")


class TestListaEGravacaoKid3(unittest.TestCase):
    def test_carregar_lista_com_prefixo_music(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mp3 = base / "Artista - Faixa.mp3"
            mp3.write_bytes(b"")
            lista = base / "musicas_sem_letra.txt"
            lista.write_text(
                "# Comentário\n\nMusic\\Artista - Faixa.mp3\n",
                encoding="utf-8",
            )
            encontrados, _ = carregar_lista_arquivos(lista, raiz_lista=base)
            self.assertEqual(encontrados, [mp3.resolve()])

    @unittest.skipUnless(
        AMOSTRA_REAL.is_file() and localizar_kid3_cli() is not None,
        "Requer amostra MP3 local e kid3-cli instalado.",
    )
    def test_gravar_via_kid3_preserva_id3v1_e_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copia = Path(tmp) / AMOSTRA_REAL.name
            backup_dir = Path(tmp) / "backups"
            shutil.copy2(AMOSTRA_REAL, copia)

            antes = inspecionar_faixa(copia)
            self.assertEqual(antes.estado_letra, "sem")
            self.assertTrue(antes.tem_id3v1)
            versao_original = antes.versao_id3v2

            letra = (
                "Line with 'single' & \"double\" quotes\n"
                "Linha com acentuação: çãéö\n\n"
                "[Chorus]\n"
                "Стальная броня"
            )

            # 1. Dry-run não altera o arquivo
            sim = gravar_letra_kid3(copia, letra, simular=True)
            self.assertTrue(sim.sucesso)
            self.assertEqual(inspecionar_faixa(copia).estado_letra, "sem")

            # 2. Gravação real + backup + preservação de ID3v1.1 e versão Kid3
            res = gravar_letra_kid3(copia, letra, backup_dir=backup_dir)
            self.assertTrue(res.sucesso, msg=res.mensagem)
            self.assertTrue((backup_dir / copia.name).is_file())

            depois = inspecionar_faixa(copia)
            self.assertEqual(depois.estado_letra, "com")
            self.assertTrue(depois.tem_id3v1, "ID3v1.1 deve permanecer intacta!")
            self.assertEqual(depois.versao_id3v2, versao_original)
            self.assertEqual(depois.artista, antes.artista)
            self.assertEqual(depois.titulo, antes.titulo)
            self.assertEqual(ler_letra_kid3(copia, tag_numero=2), letra)
            if antes.tem_apev2:
                import mutagen.apev2 as mape

                ape = mape.APEv2(str(copia))
                self.assertEqual(str(ape.get("LYRICS", "")), letra)

            # 3. Bloqueio de sobrescrita acidental
            segunda = gravar_letra_kid3(copia, "Outra letra", sobrescrever_existente=False)
            self.assertFalse(segunda.sucesso)


if __name__ == "__main__":
    unittest.main()
