"""La forma del balloon letta dalla tavola, l'enfasi, le schede e i difetti del QA."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from comics_translator.disegno import image_overlay, rifinitura
from comics_translator.disegno import pdf_translate_overlay as pto
from comics_translator.traduzione import ai_review
from comics_translator.verifica import visual_qa


def tavola(ovali, sfondo=(90, 120, 60)):
    img = np.full((600, 800, 3), sfondo, np.uint8)
    for centro, assi in ovali:
        cv2.ellipse(img, centro, assi, 0, 0, 360, (0, 0, 0), 6)
    for centro, assi in ovali:
        cv2.ellipse(img, centro, assi, 0, 0, 360, (255, 255, 255), -1)
    return img


def scrivi(img, righe):
    for x0, y0, x1, y1 in righe:
        for x in range(int(x0), int(x1) - 8, 16):
            cv2.rectangle(img, (x, int(y0) + 3), (x + 7, int(y1) - 3), (0, 0, 0), -1)


def dipinta(profili, forma):
    m = np.zeros(forma, np.uint8)
    for p in profili:
        cv2.fillPoly(m, [np.asarray(p, np.int32)], 1)
    return m


class FormaTest(unittest.TestCase):
    RIGHE = [[310, 260, 490, 290], [290, 295, 510, 325]]

    def test_balloon_chiuso_coperto_senza_uscire(self):
        img = tavola([((400, 300), (170, 90))])
        bianco = dipinta([], (600, 800))
        cv2.ellipse(bianco, (400, 300), (170, 90), 0, 0, 360, 1, -1)
        scrivi(img, self.RIGHE)
        forma = rifinitura.interno_del_balloon(img, self.RIGHE, (255, 255, 255))
        self.assertTrue(forma["chiuso"])
        m = dipinta(rifinitura.riempimento(forma, self.RIGHE, 0.18), (600, 800))
        self.assertEqual(int((m & (1 - bianco)).sum()), 0)
        self.assertGreater(m.sum(), 0.93 * bianco.sum())

    def test_balloon_attaccato_non_cancella_il_vicino(self):
        img = tavola([((300, 250), (150, 80)), ((430, 370), (150, 80))])
        mie, sue = [[220, 235, 380, 265]], [[350, 355, 510, 385]]
        scrivi(img, mie + sue)
        forma = rifinitura.interno_del_balloon(img, mie, (255, 255, 255), sue)
        self.assertTrue(forma["attaccato"])
        m = dipinta(rifinitura.riempimento(forma, mie, 0.18), (600, 800))
        self.assertEqual(int(m[355:385, 350:510].sum()), 0)
        self.assertTrue(m[235:265, 220:380].all())

    def test_due_balloon_in_un_blocco_si_dividono(self):
        img = tavola([((250, 200), (130, 70)), ((400, 330), (130, 70))])
        righe = [[170, 185, 330, 215], [320, 315, 480, 345]]
        scrivi(img, righe)
        forma = rifinitura.interno_del_balloon(img, righe, (255, 255, 255))
        self.assertEqual(rifinitura.gruppi_di_righe(forma, righe), [[0], [1]])
        self.assertEqual(rifinitura.dividi_testo("Non lo so. Forse domani.", ["I DON'T KNOW.", "MAYBE."]),
                         ["Non lo so.", "Forse domani."])
        self.assertIsNone(rifinitura.dividi_testo("Mai", ["NEVER", "EVER"]))

    def test_balloon_molto_sovrapposti_si_dividono(self):
        img = tavola([((300, 220), (190, 70)), ((400, 320), (140, 60))])
        righe = [[180, 185, 420, 215], [180, 220, 420, 250], [330, 295, 470, 325]]
        scrivi(img, righe)
        forma = rifinitura.interno_del_balloon(img, righe, (255, 255, 255))
        self.assertEqual(rifinitura.gruppi_di_righe(forma, righe), [[0, 1], [2]])

    def test_un_balloon_largo_non_si_divide(self):
        img = tavola([((400, 300), (250, 90))])
        righe = [[250, 250, 550, 285], [220, 290, 580, 325]]
        scrivi(img, righe)
        forma = rifinitura.interno_del_balloon(img, righe, (255, 255, 255))
        self.assertEqual(rifinitura.gruppi_di_righe(forma, righe), [])

    def test_titolo_sull_arte_ma_non_un_testo_lungo(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)
        self.assertTrue(rifinitura._sull_arte(img, [[100, 100, 500, 200]], (90, 90, 90), 0.18))
        self.assertFalse(rifinitura._sull_arte(
            img, [[100, 40 + 60 * k, 500, 90 + 60 * k] for k in range(8)], (90, 90, 90), 0.18))

    def test_senza_fondo_piatto_nessuna_forma(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)
        self.assertIsNone(rifinitura.interno_del_balloon(img, self.RIGHE, (255, 255, 255)))

    def test_riquadro_dentro_il_balloon(self):
        img = tavola([((400, 300), (170, 90))])
        scrivi(img, self.RIGHE)
        forma = rifinitura.interno_del_balloon(img, self.RIGHE, (255, 255, 255))
        metro = rifinitura._Metro(pto.load_fontset("comic").pick(True, False))
        box, corpo = rifinitura.riquadro_inscritto(
            forma, self.RIGHE, "NON POSSIAMO RESTARE QUI ANCORA A LUNGO", 0.18, metro, 6.0)
        for x in (box[0], box[2]):
            for y in (box[1], box[3]):
                self.assertLess(((x - 400) / 170) ** 2 + ((y - 300) / 90) ** 2, 1.0)
        self.assertGreater(corpo, 3.0)
        self.assertLessEqual(corpo, 6.0)


class EnfasiTest(unittest.TestCase):
    def test_solo_la_prima_comparsa_anche_a_cavallo_di_riga(self):
        self.assertEqual(image_overlay.parole_in_enfasi(["NON E' MIO", "PADRE, MIO!"], ["mio padre"]),
                         {(0, 2), (1, 0)})
        self.assertEqual(image_overlay.parole_in_enfasi(["MAI, MAI"], ["mai"]), {(0, 0)})
        self.assertEqual(image_overlay.parole_in_enfasi(["CIAO"], ["addio", ""]), set())

    def test_filtra_cio_che_non_e_nel_testo(self):
        self.assertEqual(ai_review.filtra_enfasi(["Mai", "forse", 3, ""], "Non lo farò mai."), ["Mai"])
        self.assertEqual(ai_review.filtra_enfasi("mai", "mai"), [])


class SchedaTest(unittest.TestCase):
    def test_scheda_nel_prompt_anche_con_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "s.md"
            f.write_text("Primus (F)", encoding="utf-8-sig")
            self.assertIn("<scheda>\nPrimus (F)\n</scheda>", ai_review.leggi_scheda(f))
        self.assertEqual(ai_review.leggi_scheda(None), "")


class DifettiTest(unittest.TestCase):
    def test_voci_storte_scartate_e_chiave_tolta(self):
        spec = {"set": {}, "replace": {}, "difetti": [
            {"pagina": 3, "id": "a", "tipo": "bordo", "nota": "x"},
            {"pagina": 9, "id": "a", "tipo": "bordo"}, {"pagina": 3, "tipo": "boh"}, "?",
            {"pagina": 3, "id": "zz", "tipo": "inglese"}]}
        buoni = visual_qa.leggi_difetti(spec, [3, 4], {"a"})
        self.assertEqual([(d["id"], d["tipo"]) for d in buoni], [("a", "bordo"), (None, "inglese")])
        self.assertEqual(set(spec), {"set", "replace"})

    def test_spec_con_e_senza_difetti(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "c.json"
            for extra in ({}, {"difetti": []}):
                f.write_text(json.dumps({"set": {}, "replace": {}, **extra}), encoding="utf-8-sig")
                self.assertIn("set", visual_qa._load_spec(f))


if __name__ == "__main__":
    unittest.main()
