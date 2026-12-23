"""Il riempimento e il riquadro di ogni balloon, letti dalla tavola originale.

Il motore sapeva gia' tradurre e decidere cosa disegnare; quello che le chat
rifacevano a mano in quasi ogni albo era la FORMA: il ripiego a banda copre un
rettangolo per riga e sui balloon ovali quei rettangoli escono dal contorno, il
testo finiva minuscolo o sopra il bordo. Ogni `.finale` si portava dietro la
stessa copia di `dentro_balloon`, `inscritto` e `rifai_righe`: ora stanno qui.

Per ogni blocco disegnato:

1. si cerca l'interno del balloon: la zona del colore del fondo che tocca le
   righe del blocco, con i buchi (le lettere) riempiti;
2. balloon chiuso: si copre tutto l'interno, e l'inglese che l'OCR non ha visto
   sparisce col resto. Balloon attaccato a un altro: solo la parte piu' vicina
   alle proprie righe. Forma aperta sulla pagina: le righe, ritagliate
   sull'interno. Mai un pixel fuori dal contorno;
3. si scrive nel rettangolo interno in cui l'italiano entra piu' grande, senza
   superare il corpo dell'inglese;
4. testo stampato sull'arte (nessun fondo piatto): le lettere si tolgono
   ricostruendo il disegno sotto (`toppa`), non con un rettangolo.

I blocchi sistemati a mano (`sbloccato_a_mano`) non si toccano.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from comics_translator.disegno import lobi as lobi_mod

NATURE_DISEGNO = ("grafica", "rumore")
MARGINE = 150            # px attorno alle righe in cui si cerca il balloon
TOLLERANZA = 45          # distanza dal colore di fondo (fondi non bianchi)
BIANCO_MINIMO = 235      # da qui in su il fondo e' "bianco"
BIANCO_PIXEL = 185       # e questi pixel ne fanno parte (antialias compreso)
SAGOMA_PIENA = 0.85      # area / inviluppo convesso di un balloon con la coda
INCHIOSTRO_ESTRANEO = 0.12  # quota di disegno dentro la forma: oltre, non e' solo testo
RIGHE_DI_TITOLO = 6      # oltre, una scritta e' un testo e non un titolo
RIGHE_DI_BALLOON = 12    # oltre, e' prosa (un'intervista): i paragrafi non si riuniscono
CORPO_SU_RIGA = 0.95     # corpo massimo rispetto all'altezza della riga inglese
ARIA_PT = 1.5            # aria fra testo e contorno
INTERLINEA = 1.16


def _impronta(valore) -> str:
    return hashlib.sha256(json.dumps(valore, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _geometria(render) -> str:
    return _impronta([render.get("box_px"), render.get("fill_poly")])


def _rettangolo(maschera, box, valore=1):
    h, w = maschera.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    if x1 > x0 and y1 > y0:
        maschera[y0:y1, x0:x1] = valore


def _contorni(maschera, ox, oy, area_minima=60):
    import cv2

    trovati, _ = cv2.findContours(maschera.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    buoni = sorted((c for c in trovati if cv2.contourArea(c) > area_minima),
                   key=lambda c: -cv2.contourArea(c))
    return [[[float(x + ox), float(y + oy)] for x, y in c.reshape(-1, 2)] for c in buoni]


def _righe_allargate(righe, scala):
    """Le righe con la loro aria: contigue in verticale, un po' piu' larghe."""
    righe = sorted(righe, key=lambda b: b[1])
    mx, my = 3.5 / scala, 1.5 / scala
    fuori = []
    for i, b in enumerate(righe):
        sopra = b[1] - my if i == 0 else min(b[1], (righe[i - 1][3] + b[1]) / 2)
        sotto = b[3] + my if i == len(righe) - 1 else max(b[3], (b[3] + righe[i + 1][1]) / 2)
        fuori.append([b[0] - mx, sopra, b[2] + mx, sotto])
    return fuori


def interno_del_balloon(img, righe, fondo, estranee=(), scala=0.18):
    """{maschera, origine, chiuso, attaccato} dell'interno, oppure None.

    `righe` e `estranee` sono riquadri in px del piano. La maschera e' in
    coordinate del ritaglio, `origine` il suo angolo.
    """
    import cv2

    h, w = img.shape[:2]
    alta = float(np.median([b[3] - b[1] for b in righe]))
    margine = int(max(MARGINE, 2.5 * alta))
    x0 = max(0, int(min(b[0] for b in righe)) - margine)
    y0 = max(0, int(min(b[1] for b in righe)) - margine)
    x1 = min(w, int(max(b[2] for b in righe)) + margine)
    y1 = min(h, int(max(b[3] for b in righe)) + margine)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    rit = img[y0:y1, x0:x1]
    proprie = np.zeros(rit.shape[:2], np.uint8)
    for b in righe:
        _rettangolo(proprie, [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0])
    if min(fondo) >= BIANCO_MINIMO:
        piatto = rit.min(2) > BIANCO_PIXEL
    else:
        piatto = np.abs(rit.astype(np.float32) - np.asarray(fondo[:3], np.float32)).max(2) \
            < TOLLERANZA
    _, etichette = cv2.connectedComponents(piatto.astype(np.uint8), connectivity=4)
    conta = np.bincount(etichette[proprie > 0])
    interno = np.zeros(rit.shape[:2], np.uint8)
    minimo = max(30, 0.02 * int(proprie.sum()))
    for i in np.flatnonzero(conta >= minimo):
        if i == 0:
            continue
        cont, _ = cv2.findContours((etichette == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(interno, cont, -1, 1, thickness=cv2.FILLED)
    if not interno.any() or interno[proprie > 0].mean() < 0.6:
        return None                       # il fondo dichiarato qui non c'e'

    piena = interno.copy()
    altre = np.zeros_like(proprie)
    for b in estranee:
        # Anche se nel ritaglio se ne vede solo un pezzo.
        una = np.zeros_like(proprie)
        _rettangolo(una, [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0])
        if una.any() and interno[una > 0].mean() > 0.5:
            altre |= una
    altre[proprie > 0] = 0
    attaccato = bool(altre.any())
    if attaccato:
        # Due battute nella stessa macchia bianca: ognuna tiene cio' che le sta
        # piu' vicino, cosi' il riempimento non cancella quella accanto.
        mie = cv2.distanceTransform(1 - proprie, cv2.DIST_L2, 3)
        loro = cv2.distanceTransform(1 - altre, cv2.DIST_L2, 3)
        interno[mie > loro] = 0
        # resta solo il pezzo che contiene le proprie righe
        _, pezzi = cv2.connectedComponents(interno, connectivity=4)
        tenuti = [i for i in np.unique(pezzi[(proprie > 0) & (interno > 0)]) if i]
        interno = np.isin(pezzi, tenuti).astype(np.uint8)
    if not interno.any():
        return None
    ys, xs = np.where(interno > 0)
    ry, rx = np.where(proprie > 0)
    chiuso = (xs.min() > 0 and ys.min() > 0
              and xs.max() < rit.shape[1] - 1 and ys.max() < rit.shape[0] - 1
              and xs.max() - xs.min() <= 2.4 * (rx.max() - rx.min()) + 90
              and ys.max() - ys.min() <= 2.8 * (ry.max() - ry.min()) + 90)
    if chiuso and not attaccato:
        # Una riga che l'OCR non ha visto e' inchiostro come un disegno: a
        # distinguerli e' la sagoma, che in un balloon e' tonda o squadrata.
        cont, _ = cv2.findContours(interno, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        grande = max(cont, key=cv2.contourArea)
        pieno = cv2.contourArea(grande) / max(1.0, cv2.contourArea(cv2.convexHull(grande)))
        attorno = cv2.dilate(proprie, np.ones((13, 13), np.uint8))
        cuore = cv2.erode(interno, np.ones((5, 5), np.uint8))
        fuori_righe = (cuore > 0) & (attorno == 0)
        if pieno < SAGOMA_PIENA and fuori_righe.any() \
                and (~piatto[fuori_righe]).mean() > INCHIOSTRO_ESTRANEO:
            chiuso = False                # c'e' un disegno dentro: non lo si copre
    sagoma = interno.copy()                # con i buchi delle lettere riempiti
    sfuggite = np.zeros_like(interno)
    if not chiuso:
        # Lettere che l'OCR non ha letto (una "I" isolata, i puntini, una riga
        # corsiva): macchie alte come una riga, accanto alle proprie righe.
        vicino = np.zeros_like(proprie)
        _rettangolo(vicino, [rx.min() - alta, ry.min() - 0.8 * alta,
                             rx.max() + alta, ry.max() + 0.8 * alta])
        macchie = ((~piatto) & (interno > 0) & (proprie == 0)).astype(np.uint8)
        _, segni, misure, _ = cv2.connectedComponentsWithStats(macchie, connectivity=8)
        for i in range(1, len(misure)):
            mx, my, mw, mh = misure[i][:4]
            if mh <= 1.2 * alta and mw <= 1.5 * alta and misure[i][4] >= 6 \
                    and vicino[my:my + mh, mx:mx + mw].all():
                _rettangolo(sfuggite, [mx - 3, my - 3, mx + mw + 3, my + mh + 3])
        sfuggite &= interno
        # Fuori dalle righe si puo' scrivere solo sul fondo vero, non sui buchi.
        interno &= (piatto | (sfuggite > 0)
                    | (cv2.dilate(proprie, np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8)
    return {"maschera": interno, "origine": (x0, y0), "chiuso": chiuso,
            "sfuggite": sfuggite, "piena": piena,
            "sagoma": sagoma, "attaccato": attaccato}


def riempimento(forma, righe, scala, scritti=()):
    """I profili da coprire: tutto l'interno se e' chiuso, altrimenti le righe."""
    import cv2

    ox, oy = forma["origine"]
    interno = forma["maschera"]
    if forma["chiuso"]:
        # Si sta un pixel dentro il contorno, non dentro il confine con il vicino:
        # li' resterebbe una riga di lettere tagliate.
        coperta = cv2.erode(forma["piena"], np.ones((3, 3), np.uint8)) & interno
    else:
        coperta = np.zeros_like(interno)
        for b in _righe_allargate(righe, scala):
            _rettangolo(coperta, [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy])
        # Il disegno scrive solo dentro l'area coperta: ci va anche il riquadro
        # scelto, che sta sul fondo piatto e quindi non cancella niente.
        for b in scritti:
            _rettangolo(coperta, [b[0] - ox - 2, b[1] - oy - 2, b[2] - ox + 2, b[3] - oy + 2])
        coperta |= forma["sfuggite"]
        coperta &= interno
    return _contorni(coperta, ox, oy)


def riquadro_inscritto(forma, righe, testo, scala, metro, corpo_massimo):
    """(riquadro px, corpo) in cui il testo entra piu' grande dentro la forma."""
    import cv2

    ox, oy = forma["origine"]
    interno = forma["maschera"].copy()
    if not forma["chiuso"]:
        # Senza contorno non si sa dove finisce il balloon: poco oltre le righe.
        limite = np.zeros_like(interno)
        aria = int(round(ARIA_PT / scala))
        dx = 0.12 * (max(b[2] for b in righe) - min(b[0] for b in righe)) + aria
        dy = 0.10 * (max(b[3] for b in righe) - min(b[1] for b in righe)) + aria
        _rettangolo(limite, [min(b[0] for b in righe) - ox - dx, min(b[1] for b in righe) - oy - dy,
                             max(b[2] for b in righe) - ox + dx, max(b[3] for b in righe) - oy + dy])
        interno &= limite
    aria = max(1, int(round(ARIA_PT / scala)))
    # il bordo del ritaglio conta come contorno
    bordata = cv2.copyMakeBorder(interno, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distanza = cv2.distanceTransform(bordata, cv2.DIST_L2, 5)[1:-1, 1:-1]
    interno = (distanza > aria).astype(np.uint8)
    if not interno.any():
        return None
    # La coda allunga la sagoma e sposterebbe il centro: si toglie con
    # un'apertura larga, poi si guarda il corpo del balloon.
    ys, xs = np.where(interno > 0)
    raggio = max(4, int(0.175 * min(xs.max() - xs.min(), ys.max() - ys.min())))
    # apertura con un disco, fatta con due distanze: con morphologyEx e un
    # nucleo cosi' largo costava piu' di tutto il resto messo insieme
    eroso = (cv2.distanceTransform(np.pad(interno, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
             > raggio).astype(np.uint8)
    corpo = (cv2.distanceTransform(1 - eroso, cv2.DIST_L2, 5) <= raggio).astype(np.uint8) \
        if eroso.any() else eroso
    if not corpo.any():
        corpo = interno
    ys, xs = np.where(corpo > 0)
    centri = {(int((xs.min() + xs.max()) / 2), int((ys.min() + ys.max()) / 2)),
              (int((min(b[0] for b in righe) + max(b[2] for b in righe)) / 2 - ox),
               int((min(b[1] for b in righe) + max(b[3] for b in righe)) / 2 - oy))}
    h, w = corpo.shape
    dist = cv2.distanceTransform(np.pad(corpo, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    alto, largo = np.unravel_index(int(dist.argmax()), dist.shape)
    centri.add((int(largo), int(alto)))
    migliore = None
    for cx, cy in centri:
        if not (0 <= cx < w and 0 <= cy < h and corpo[cy, cx]):
            continue
        # quanto spazio c'e' a sinistra e a destra del centro, riga per riga
        destra = np.argmin(np.c_[corpo[:, cx:], np.zeros(h, np.uint8)], axis=1)
        sinistra = np.argmin(np.c_[corpo[:, cx::-1], np.zeros(h, np.uint8)], axis=1)
        mezza = np.minimum(sinistra, destra)
        libero_su = int(np.argmin(np.r_[mezza[cy::-1] > 0, False]))
        libero_giu = int(np.argmin(np.r_[mezza[cy:] > 0, False]))
        massimo = min(libero_su, libero_giu)
        for mh in np.unique(np.linspace(6, max(6, massimo - 1), 28).astype(int)):
            if mh >= massimo:
                break
            mw = int(mezza[cy - mh:cy + mh + 1].min())
            if mw < 6:
                continue
            box = [cx - mw + ox, cy - mh + oy, cx + mw + ox, cy + mh + oy]
            size = metro.corpo(testo, 2 * mw * scala - 3.0, 2 * mh * scala - 3.0, corpo_massimo)
            if size is None:
                continue
            # a parita' di corpo il riquadro piu' largo: meno righe, piu' ordinate
            chiave = (round(size * 4), mw * mh)
            if migliore is None or chiave > migliore[0]:
                migliore = (chiave, [float(v) for v in box], size)
    return migliore and (migliore[1], migliore[2])


class _Metro:
    """Misure del testo in cache: `Font.text_length` a ogni prova costava minuti.

    La larghezza e' proporzionale al corpo, quindi ogni parola si misura una
    volta sola a corpo 1.
    """

    def __init__(self, font):
        self.font = font
        self.note = {}

    def largo(self, parola) -> float:
        if parola not in self.note:
            self.note[parola] = self.font.text_length(parola, 100.0) / 100.0
        return self.note[parola]

    def corpo(self, testo, larghezza, altezza, massimo, minimo=3.0):
        """Il corpo piu' grande (a passi di 0,25) che entra, o None."""
        parole = [self.largo(p) for p in testo.split()]
        if not parole:
            return None
        spazio = self.largo(" ")

        def entra(corpo):
            if max(parole) * corpo > larghezza:
                return False
            righe, usata = 1, 0.0
            for p in parole:
                nuova = p if not usata else usata + spazio + p
                if nuova * corpo > larghezza:
                    righe, usata = righe + 1, p
                else:
                    usata = nuova
            return righe * corpo * INTERLINEA <= altezza

        if not entra(minimo):
            return None
        basso, alto = 0, int(max(0.0, massimo - minimo) / 0.25)
        while basso < alto:
            medio = (basso + alto + 1) // 2
            if entra(minimo + medio * 0.25):
                basso = medio
            else:
                alto = medio - 1
        return minimo + basso * 0.25


def quota_piatta(img, righe, fondo) -> float:
    """Quanta parte delle righe ha il colore del fondo: bassa = testo sull'arte.

    Le lettere coprono un terzo della riga; il resto, su un balloon o una
    didascalia, e' tutto dello stesso colore.
    """
    parti = [img[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)].reshape(-1, 3)
             for x0, y0, x1, y1 in righe]
    tutti = np.concatenate(parti).astype(np.float32) if parti else np.empty((0, 3))
    if not len(tutti):
        return 1.0
    return float((np.abs(tutti - np.asarray(fondo[:3], np.float32)).max(1) < TOLLERANZA).mean())


def _macchie_a_lettera(selezione, zona, alta):
    """Le macchie della selezione che hanno la taglia di una lettera."""
    import cv2

    n, segni, misure, _ = cv2.connectedComponentsWithStats(
        (selezione & zona).astype(np.uint8), connectivity=8)
    buone = [i for i in range(1, n)
             if 0.35 * alta <= misure[i][3] <= 1.15 * alta and misure[i][2] <= 2.5 * alta]
    return np.isin(segni, buone), len(buone)


def titolo_chiaro(img, righe) -> bool:
    """Il lettering stampato sull'arte e' bianco (con il bordo scuro) o nero?"""
    chiare = scure = 0
    for x0, y0, x1, y1 in righe:
        rit = img[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
        if not rit.size:
            continue
        zona = np.ones(rit.shape[:2], bool)
        chiare += _macchie_a_lettera(rit.min(2) > 225, zona, y1 - y0)[1]
        scure += _macchie_a_lettera(rit.max(2) < 60, zona, y1 - y0)[1]
    return chiare >= scure


def lettere(rit, chiaro, righe):
    """Maschera delle lettere dentro le righe (px del ritaglio), bordo compreso."""
    import cv2

    maschera = np.zeros(rit.shape[:2], np.uint8)
    grigio = cv2.cvtColor(np.ascontiguousarray(rit), cv2.COLOR_RGB2GRAY)
    for b in righe:
        alta = max(1.0, b[3] - b[1])
        zona = np.zeros_like(maschera)
        _rettangolo(zona, [b[0] - 0.15 * alta, b[1] - 0.1 * alta, b[2] + 0.4 * alta, b[3] + 0.1 * alta])
        dentro = zona > 0
        if not dentro.any():
            continue
        presa, quante = _macchie_a_lettera(
            (rit.min(2) > 215) if chiaro else (rit.max(2) < 75), dentro, alta)
        if quante < 2:
            soglia, _ = cv2.threshold(grigio[dentro].reshape(-1, 1), 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            presa = dentro & ((grigio > soglia) if chiaro else (grigio <= soglia))
        else:
            # Punti e virgole: piccoli, sulla linea di base, fuori taglia per una lettera.
            n, segni, misure, _ = cv2.connectedComponentsWithStats(
                ((((rit.min(2) > 215) if chiaro else (rit.max(2) < 75)) & dentro)).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                x, y, w, h = misure[i][:4]
                if 0.08 * alta <= h <= 0.4 * alta and 0.08 * alta <= w <= 0.35 * alta and \
                        y + h / 2 > b[1] + 0.6 * alta:
                    presa = presa | (segni == i)
        # il bordo e l'ombra delle lettere stanno in un quarto della loro altezza
        lato = max(5, int(0.46 * alta)) | 1
        maschera |= cv2.dilate(presa.astype(np.uint8),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lato, lato)))
    return maschera


def _sull_arte(img, righe, fondo, scala) -> bool:
    """Titolo o didascalia stampati sul disegno, senza un fondo loro."""
    # Un testo fitto (un'intervista) riempie le righe d'inchiostro anche su un
    # fondo uniforme: un titolo pero' ha poche righe.
    if len(righe) > RIGHE_DI_TITOLO:
        return False
    if quota_piatta(img, righe, fondo) >= 0.5:
        return False
    forma = interno_del_balloon(img, righe, fondo, (), scala)
    if forma is None:
        return True
    ox, oy = forma["origine"]
    parte = forma["maschera"][max(0, int(min(b[1] for b in righe)) - oy):int(max(b[3] for b in righe)) - oy,
                              max(0, int(min(b[0] for b in righe)) - ox):int(max(b[2] for b in righe)) - ox]
    return bool(parte.size) and parte.mean() < 0.95


def gruppi_di_righe(forma, righe) -> list[list[int]]:
    """Gli indici delle righe di ogni balloon, se la forma ne contiene piu' di uno.

    Due balloon uniti da una strozzatura si staccano erodendo la sagoma; uno
    solo, per quanto largo, resta in un pezzo.
    """
    import cv2

    ox, oy = forma["origine"]
    dist = cv2.distanceTransform(np.pad(forma["sagoma"], 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if not forma["chiuso"]:
        # Una macchia bianca aperta puo' allargarsi nella vignetta: conta solo
        # quella attorno alle righe.
        vicino = np.zeros_like(forma["sagoma"])
        aria = 0.5 * float(np.median([b[3] - b[1] for b in righe]))
        _rettangolo(vicino, [min(b[0] for b in righe) - ox - aria, min(b[1] for b in righe) - oy - aria,
                             max(b[2] for b in righe) - ox + aria, max(b[3] for b in righe) - oy + aria])
        dist = dist * vicino
    h, w = dist.shape
    centri = [(min(w - 1, max(0, int((b[0] + b[2]) / 2 - ox))),
               min(h - 1, max(0, int((b[1] + b[3]) / 2 - oy)))) for b in righe]
    for quota in np.arange(0.35, 0.86, 0.05):
        n, pezzi = cv2.connectedComponents((dist > quota * dist.max()).astype(np.uint8))
        visti = sorted({int(pezzi[y, x]) for x, y in centri} - {0})
        if len(visti) < 2:
            continue
        # Una strozzatura vera, non un'increspatura della sagoma.
        if min(dist[pezzi == i].max() for i in visti) < 1.15 * quota * dist.max():
            continue
        lontani = np.stack([cv2.distanceTransform((pezzi != i).astype(np.uint8), cv2.DIST_L2, 3)
                            for i in visti])
        di_chi = [int(lontani[:, y, x].argmin()) for x, y in centri]
        gruppi = [[i for i, g in enumerate(di_chi) if g == k] for k in range(len(visti))]
        return sorted((g for g in gruppi if g), key=min)
    return _taglio_fra_rientranze(forma["sagoma"], centri,
                                  float(np.median([b[3] - b[1] for b in righe])))


def _taglio_fra_rientranze(maschera, centri, alta) -> list[list[int]]:
    """Due balloon molto sovrapposti: niente strozzatura, ma due rientranze.

    La linea che le unisce separa le battute se passa fra le righe, lontana da
    tutte. Le rientranze ai lati di una coda non dividono nessuna riga.
    """
    import cv2

    cont, _ = cv2.findContours(maschera, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cont:
        return []
    c = max(cont, key=cv2.contourArea)
    try:
        difetti = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
    except cv2.error:
        return []                          # contorno che si tocca da solo
    if difetti is None:
        return []
    c = c.reshape(-1, 2)
    punti = [(float(d[3]) / 256, c[int(d[2])]) for d in np.asarray(difetti).reshape(-1, 4)]
    punti = sorted((p for p in punti if p[0] > 0.3 * alta), key=lambda p: -p[0])[:5]
    migliore = None
    for i, (pa, a) in enumerate(punti):
        for pb, b in punti[i + 1:]:
            dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
            lungo = float(np.hypot(dx, dy))
            if lungo < alta:
                continue
            lati = [(dx * (y - a[1]) - dy * (x - a[0])) / lungo for x, y in centri]
            if min(abs(v) for v in lati) < 0.3 * alta:
                continue
            su = [k for k, v in enumerate(lati) if v < 0]
            giu = [k for k, v in enumerate(lati) if v >= 0]
            if su and giu and (migliore is None or min(pa, pb) > migliore[0]):
                migliore = (min(pa, pb), sorted([su, giu], key=min))
    return migliore[1] if migliore else []


def dividi_testo(testo, inglesi) -> list[str] | None:
    """La traduzione in tanti pezzi quanti i balloon, in proporzione all'inglese.

    Si taglia fra due frasi; se le frasi non bastano, dopo una virgola o una
    lineetta. Se non c'e' un punto sensato non si divide: None.
    """
    from comics_translator.disegno.lobi import frasi

    totale = sum(len(t) for t in inglesi)
    if len(inglesi) < 2 or not totale:
        return None
    unita = frasi(testo)
    if len(unita) < len(inglesi):
        unita = [p for p in re.split(r"(?<=[,;:.!?…])\s+|(?<=--)\s*(?=\w)", testo) if p.strip()]
    if len(unita) < len(inglesi):
        return None
    lunghezza = sum(len(u) for u in unita)
    pezzi, inizio, fatti, attesi = [], 0, 0, 0.0
    for k, inglese in enumerate(inglesi[:-1]):
        attesi += len(inglese) / totale * lunghezza
        ultimo = len(unita) - (len(inglesi) - 1 - k)
        fine, corsa, meglio = inizio, fatti, None
        for i in range(inizio, ultimo):
            corsa += len(unita[i])
            if meglio is None or abs(corsa - attesi) < meglio[0]:
                meglio = (abs(corsa - attesi), i + 1, corsa)
        fine, fatti = meglio[1], meglio[2]
        pezzi.append(" ".join(unita[inizio:fine]).strip())
        inizio = fine
    pezzi.append(" ".join(unita[inizio:]).strip())
    return pezzi


def _lobi_rifiniti(forma, block, page, righe, scala, metro, massimo, maiuscolo):
    """[{box_px, testo, profili}] per un blocco che copre piu' balloon, o []."""
    import cv2

    coppie = lobi_mod.righe_del_blocco(block, page)
    if len(coppie) < 2:
        return []
    gruppi = gruppi_di_righe(forma, [b for b, _ in coppie])
    pezzi = len(gruppi) > 1 and dividi_testo(
        block["testo"], [" ".join(coppie[i][1] for i in g) for g in gruppi])
    if not pezzi:
        return []
    ox, oy = forma["origine"]
    distanze = []
    for g in gruppi:
        m = np.zeros_like(forma["maschera"])
        for i in g:
            b = coppie[i][0]
            _rettangolo(m, [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy])
        distanze.append(cv2.distanceTransform(1 - m, cv2.DIST_L2, 3))
    chi = np.stack(distanze).argmin(0)
    lobi = []
    for k, (g, pezzo) in enumerate(zip(gruppi, pezzi)):
        parte = dict(forma, maschera=(forma["maschera"] & (chi == k)).astype(np.uint8))
        sue = [coppie[i][0] for i in g]
        trovato = riquadro_inscritto(parte, sue, pezzo.upper() if maiuscolo else pezzo,
                                     scala, metro, massimo)
        if not trovato:
            return []
        box, _ = trovato
        lobi.append({"box_px": box, "testo": pezzo,
                     "profili": riempimento(parte, sue, scala, [box])})
    return lobi


def _ha_lobi(officina, block, page):
    render = block["_render"]
    if render.get("p3_membri") or render.get("p3_multilobo") or render.get("compound_per_lobi"):
        return True
    return bool(lobi_mod.prepara(render, lobi_mod.righe_del_blocco(block, page),
                                 block.get("testo") or "", ()))


def _stesso_balloon(img, a, b, estranee, fondo, scala) -> bool:
    """Le righe di `a` e `b` sono una battuta sola che l'OCR ha spezzato?"""
    import cv2

    alta = float(np.median([r[3] - r[1] for r in a + b]))
    ax0, ax1 = min(r[0] for r in a), max(r[2] for r in a)
    bx0, bx1 = min(r[0] for r in b), max(r[2] for r in b)
    if min(ax1, bx1) - max(ax0, bx0) < 0.3 * min(ax1 - ax0, bx1 - bx0):
        return False
    vuoto = max(min(r[1] for r in b) - max(r[3] for r in a),
                min(r[1] for r in a) - max(r[3] for r in b))
    if vuoto > 1.5 * alta:
        return False
    arte = _sull_arte(img, a, fondo, scala), _sull_arte(img, b, fondo, scala)
    if any(arte):
        # Le righe di un titolo: stesso margine sinistro e stessa altezza.
        ha, hb = (float(np.median([r[3] - r[1] for r in x])) for x in (a, b))
        return all(arte) and vuoto < 0.4 * alta and abs(ax0 - bx0) < 0.5 * alta \
            and max(ha, hb) < 1.3 * min(ha, hb)
    forma = interno_del_balloon(img, a + b, fondo, estranee, scala)
    if forma is None or (not forma["chiuso"] and vuoto > 0.6 * alta):
        return False
    ox, oy = forma["origine"]
    _, pezzi = cv2.connectedComponents(forma["maschera"], connectivity=4)
    h, w = pezzi.shape
    chi = {int(pezzi[min(h - 1, max(0, int((r[1] + r[3]) / 2 - oy))),
                     min(w - 1, max(0, int((r[0] + r[2]) / 2 - ox)))]) for r in a + b}
    return len(chi) == 1 and 0 not in chi and not gruppi_di_righe(forma, a + b)


def _gia_detto(pezzo, intero) -> bool:
    """Il pezzo era protetto e il modello ne ha gia' messo il senso nell'altro."""
    if not pezzo.get("salta"):
        return False
    parole = re.findall(r"\w{3,}", pezzo["testo"].casefold())
    dette = set(re.findall(r"\w{3,}", intero["testo"].casefold()))
    return bool(parole) and all(p in dette for p in parole)


def riunisci(officina, page, blocchi, img) -> list[str]:
    """Riunisce i blocchi che l'OCR ha ricavato da un balloon solo.

    Scritti separati avevano ognuno il suo corpo: "C'E'" grande e sotto
    "QUALCUN ALTRO QUI." minuscolo. Il primo prende righe e testo del secondo.
    """
    numero, fatti = page["numero"], []
    fusi = {b.get("unisci_con") for b in blocchi if b.get("unisci_con")}

    def candidato(b):
        r = b.get("_render") or {}
        # Un pezzo protetto ma tradotto come battuta e' inglese che resterebbe.
        vivo = not b.get("salta") or b.get("natura") in ("dialogo", "didascalia")
        return (vivo and (b.get("testo") or "").strip()
                and r.get("tipo") == "immagine" and not r.get("sbloccato_a_mano")
                and not r.get("rifinitura") and b.get("natura") not in NATURE_DISEGNO
                and not b.get("unisci_con") and b["id"] not in fusi
                and 0 < len(officina.box_righe(b)) <= RIGHE_DI_BALLOON
                and not _ha_lobi(officina, b, page))

    vivi = sorted((b for b in blocchi if candidato(b)),
                  key=lambda b: min(r[1] for r in officina.box_righe(b)))
    i = 0
    while i < len(vivi):
        a, j = vivi[i], i + 1
        while j < len(vivi):
            b = vivi[j]
            ra, rb = officina.box_righe(a), officina.box_righe(b)
            fa, fb = (x["_render"].get("bg") or (255, 255, 255) for x in (a, b))
            altre = [r for c in blocchi if c is not a and c is not b for r in officina.box_righe(c)]
            altre = [r for r in altre if not any(lobi_sovrapposti(r, q) for q in ra + rb)]
            if not (a.get("salta") and b.get("salta")) and \
                    max(abs(x - y) for x, y in zip(fa, fb)) < 30 and \
                    _stesso_balloon(img, ra, rb, altre, fa, float(a["_render"]["scale"])):
                resta, tolto = (b, a) if a.get("salta") else (a, b)
                testo, enfasi = resta["testo"].strip(), list(resta.get("enfasi") or [])
                if not _gia_detto(tolto, resta):
                    testo = a["testo"].strip() + " " + b["testo"].strip()
                    enfasi = list(a.get("enfasi") or []) + list(b.get("enfasi") or [])
                vecchio = resta["_render"]
                a["salta"] = b["salta"] = True       # cosi' le righe si possono liberare
                nuovo = officina.nuovo_blocco(
                    numero, list(a["sorgente"]["righe"]) + list(b["sorgente"]["righe"]), testo,
                    "rifinitura", "stesso balloon: %s e %s" % (a["id"], b["id"]), sfondo="banda",
                    bg=vecchio.get("bg"), upper=bool(vecchio.get("upper")),
                    light_text=bool(vecchio.get("light_text")), natura=resta.get("natura"))
                if enfasi:
                    nuovo["enfasi"] = enfasi
                fatti.append(nuovo["id"])
                blocchi[:] = [x for x in page["blocchi"] if isinstance(x, dict)]
                vivi[i] = a = nuovo
                vivi.pop(j)
                j = i + 1
            else:
                j += 1
        i += 1
    return fatti


def rifinisci(officina) -> list[dict]:
    """Rifa' forma e riquadro dei blocchi disegnati. Ripetibile.

    Un blocco gia' rifinito si ritocca solo se da allora e' cambiato il testo:
    se e' cambiata la geometria l'ha mossa qualcun altro (la riparazione), e ha
    avuto le sue ragioni.
    """
    from comics_translator.disegno import pdf_translate_overlay as pto

    if officina.sorgente is None:
        return []
    metro = _Metro(pto.load_fontset("comic").pick(True, False))
    fatti = []
    for numero, page in list(officina.pagine.items()):
        blocchi = [b for b in page.get("blocchi", []) if isinstance(b, dict)]
        fusi = {b.get("unisci_con") for b in blocchi if b.get("unisci_con") and not b.get("salta")}
        if officina.immagine(numero) is not None:
            for assorbito in riunisci(officina, page, blocchi, officina.immagine(numero)):
                fatti.append({"pagina": numero, "id": assorbito, "modo": "riunito"})
        for block in blocchi:
            render = block.get("_render") or {}
            testo = (block.get("testo") or "").strip()
            if block.get("salta") or not testo or render.get("tipo") != "immagine":
                continue
            if render.get("sbloccato_a_mano"):
                continue
            nota = render.get("rifinitura")
            if nota and (nota["geometria"] != _geometria(render) or nota["testo"] == _impronta(testo)):
                continue
            righe = officina.box_righe(block)
            img = officina.immagine(numero)
            if not righe or img is None:
                continue
            voce = _rifinisci_blocco(officina, block, page, blocchi, righe, img, metro,
                                     fuso=block["id"] in fusi or bool(block.get("unisci_con")))
            if voce:
                render["rifinitura"] = {"modo": voce["modo"], "geometria": _geometria(render),
                                        "testo": _impronta(testo)}
                fatti.append({"pagina": numero, "id": block["id"], **voce})
    return fatti


def _rifinisci_blocco(officina, block, page, blocchi, righe, img, metro, fuso):
    render = block["_render"]
    scala = float(render["scale"])
    numero = page["numero"]
    proprie_id = set((block.get("sorgente") or {}).get("righe") or [])
    if fuso:
        for altro in blocchi:
            if altro.get("unisci_con") == block["id"] or block.get("unisci_con") == altro["id"]:
                proprie_id |= set((altro.get("sorgente") or {}).get("righe") or [])
    per_id = officina.righe(numero)
    # Pezzi protetti il cui senso e' gia' in questa battuta ("NIGHT..." dopo "di
    # notte"): se stanno nello stesso balloon si coprono e basta.
    detti = {altro["id"] for altro in blocchi if altro is not block and altro.get("salta")
             and altro.get("natura") in ("dialogo", "didascalia") and _gia_detto(altro, block)}
    muti = [q for altro in blocchi if altro["id"] in detti for q in officina.box_righe(altro)]
    estranee = [per_id[i]["box_px"] for altro in blocchi
                if altro is not block and altro["id"] not in detti
                for i in (altro.get("sorgente") or {}).get("righe") or []
                if i in per_id and i not in proprie_id and per_id[i].get("box_px")]
    estranee = [b for b in estranee if not any(lobi_sovrapposti(b, r) for r in righe)]
    lobato = _ha_lobi(officina, block, page)

    fondo = tuple(render.get("bg") or (255, 255, 255))
    forma = interno_del_balloon(img, righe, fondo, estranee, scala)
    if forma is None:
        nuovo = officina.colore_della_banda(numero, righe, pad=5)
        if max(abs(a - b) for a, b in zip(nuovo, fondo)) > 12:
            forma = interno_del_balloon(img, righe, nuovo, estranee, scala)
            if forma is not None:
                render["bg"] = [round(v, 1) for v in nuovo]
                render["light_text"] = officina.testo_chiaro(numero, righe, nuovo)
    if forma is not None:
        for q in muti:
            _rettangolo(forma["sfuggite"], [q[0] - forma["origine"][0], q[1] - forma["origine"][1],
                                            q[2] - forma["origine"][0], q[3] - forma["origine"][1]])
        forma["sfuggite"] &= forma["maschera"]
    altezze = sorted(b[3] - b[1] for b in righe)
    massimo = max(5.0, CORPO_SU_RIGA * altezze[len(altezze) // 2] * scala)

    if _sull_arte(img, righe, fondo, scala):
        forma = None                      # chiazze del colore giusto, non un balloon
    elif forma is None:
        return None
    if forma is None:
        from comics_translator.disegno.operazioni import rettangoli, unione
        # Testo sull'arte: si ricostruisce il disegno sotto le lettere.
        render["toppa"] = [list(b) for b in righe]
        render["light_text"] = titolo_chiaro(img, righe)
        render["fill_poly"] = rettangoli(righe, 6)
        render["source_overlap"] = []     # si tolgono solo le proprie lettere
        if not fuso and not lobato:
            x0, y0, x1, y1 = unione(righe)
            largo = 0.08 * (x1 - x0)
            render["box_px"] = [x0 - largo, y0 - 4, x1 + largo, y1 + 4]
            render["base_size"] = round(massimo, 3)
        officina._marca(block, "rifinitura", "testo stampato sull'arte")
        return {"modo": "toppa"}

    maiuscolo = bool(render.get("upper"))
    modo = "chiuso" if forma["chiuso"] else "righe"
    if forma["attaccato"]:
        modo += "+attaccato"
    lobi, scritti = [], []
    render.pop("lobi_rifiniti", None)
    if not fuso and not lobato:
        lobi = _lobi_rifiniti(forma, block, page, righe, scala, metro, massimo, maiuscolo)
        testo = block["testo"].upper() if maiuscolo else block["testo"]
        trovato = riquadro_inscritto(forma, righe, testo, scala, metro, massimo)
        if trovato:
            render["box_px"], corpo = trovato
            render["base_size"] = round(massimo if lobi else corpo, 3)
            render.pop("testo_illeggibile", None)
            scritti = [render["box_px"]]
        if lobi:
            render["lobi_rifiniti"] = {"testo": _impronta(block["testo"].strip()), "lobi": lobi}
            scritti = [lobo["box_px"] for lobo in lobi]
            modo += "+diviso"
    profili = riempimento(forma, righe, scala, scritti)
    if not profili:
        return None
    render.pop("toppa", None)
    render["fill_poly"] = profili
    render["banda"] = False
    if forma["chiuso"]:
        # Le righe vicine stanno gia' sotto il riempimento o sono di un altro
        # balloon: riquadrarle una per una farebbe uscire il bianco dal contorno.
        render["source_overlap"] = []
    officina._marca(block, "rifinitura", "forma letta dalla tavola (%s)" % modo)
    return {"modo": modo}


def lobi_sovrapposti(a, b, quota=0.4) -> bool:
    """Le due righe sono la stessa letta due volte dall'OCR."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy > quota * max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
