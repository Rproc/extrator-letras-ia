"""Testes do fluxo de rascunhos na pasta de revisão."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from extrator_letras.revisao import (
    listar_itens_revisao,
    marcar_como_gravado,
    salvar_rascunho_revisao,
)


class TestRevisao(unittest.TestCase):
    def test_ciclo_rascunho_edicao_e_gravacao(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / "revisao"
            audio = Path(tmp) / "Stonefield - Sister.mp3"
            audio.write_bytes(b"fake")

            item = salvar_rascunho_revisao(
                pasta_revisao=pasta,
                arquivo_audio=audio,
                texto="Linha 1\nLinha 2",
                lrc="[00:01.00] Linha 1\n[00:04.00] Linha 2",
                origem="ia_local",
            )
            self.assertTrue(item.txt_path.is_file())
            self.assertTrue(item.lrc_path.is_file())
            self.assertTrue(item.meta_path.is_file())
            self.assertFalse(item.foi_editado())

            # Edição humana do .txt
            item.txt_path.write_text("Linha 1 corrigida\nLinha 2\n", encoding="utf-8")
            itens = listar_itens_revisao(pasta)
            self.assertEqual(len(itens), 1)
            self.assertTrue(itens[0].foi_editado())
            self.assertEqual(itens[0].ler_letra_atual(), "Linha 1 corrigida\nLinha 2")

            # Sem sobrescrever preserva edição humana
            salvar_rascunho_revisao(
                pasta_revisao=pasta,
                arquivo_audio=audio,
                texto="Outro texto",
                sobrescrever=False,
            )
            self.assertEqual(itens[0].ler_letra_atual(), "Linha 1 corrigida\nLinha 2")

            marcar_como_gravado(itens[0], detalhe={"ok": True})
            recarregado = listar_itens_revisao(pasta)[0]
            self.assertEqual(recarregado.meta["status"], "gravado")


if __name__ == "__main__":
    unittest.main()
