
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

FOLDER = Path(__file__).parent
FOLDER_ZDJEC = FOLDER / "money_img"
MODEL = FOLDER / "model" / "best.pt"
ROZSZERZENIA = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Wartość każdego nominału w groszach. Klasy modelu mają postać "2zl_przod", "50gr_tyl".
WARTOSCI = {"1gr": 1, "2gr": 2, "5gr": 5, "10gr": 10, "20gr": 20, "50gr": 50,
            "1zl": 100, "2zl": 200, "5zl": 500}

# Kolor ramki dla każdego nominału (BGR).
KOLORY = {"1gr": (60, 180, 255), "2gr": (0, 140, 255), "5gr": (0, 80, 220),
          "10gr": (200, 200, 200), "20gr": (160, 160, 160), "50gr": (120, 120, 120),
          "1zl": (255, 200, 0), "2zl": (0, 215, 255), "5zl": (0, 255, 120)}


# Korekta po kolorze. 1 gr i 10 gr (tak samo 2/20 i 5/50 gr) mają prawie ten sam wzór,
# więc sieć potrafi je pomylić. Różni je kolor: 1, 2, 5 gr są złote/miedziane,
# a 10, 20, 50 gr srebrne (szare, niskie nasycenie w HSV).
# Nasycenie zależy od światła (żółte światło "barwi" też srebrne monety), więc porównujemy
# monety z tego samego zdjęcia: najbardziej nasycona moneta uznana za 1/2/5 gr jest
# wzorcem miedzi, a moneta uznana za 1/2/5 gr, która ma mniej niż 45% jej nasycenia,
# jest w rzeczywistości srebrna -> 10/20/50 gr.
MIEDZIANE_NA_SREBRNE = {"1gr": "10gr", "2gr": "20gr", "5gr": "50gr"}
PROG_WZGLEDNY = 0.45   # ułamek nasycenia wzorca, poniżej którego moneta jest srebrna
MIN_WZORZEC = 100      # wzorzec musi być wyraźnie miedziany, inaczej nic nie zmieniamy


def nasycenie_srodka(hsv, box) -> float:
    """Mediana nasycenia (kanał S w HSV) w środkowej części monety."""
    x1, y1, x2, y2 = (int(v) for v in box)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    r = max(2, min(x2 - x1, y2 - y1) // 4)
    wycinek = hsv[max(0, cy - r):cy + r, max(0, cx - r):cx + r, 1]
    return float(np.median(wycinek)) if wycinek.size else 0.0


def popraw_kolorem(nominaly, nasycenia, prog=PROG_WZGLEDNY):
    """Zamienia 1/2/5 gr na 10/20/50 gr, jeśli moneta jest dużo szarsza od miedzianych.

    Zwraca nową listę nominałów i listę flag, które monety zostały poprawione.
    """
    miedziane = [s for n, s in zip(nominaly, nasycenia) if n in MIEDZIANE_NA_SREBRNE]
    wzorzec = max(miedziane, default=0)
    if len(miedziane) < 2 or wzorzec < MIN_WZORZEC:
        return list(nominaly), [False] * len(nominaly)
    nowe, flagi = [], []
    for n, s in zip(nominaly, nasycenia):
        zmiana = n in MIEDZIANE_NA_SREBRNE and s < prog * wzorzec
        nowe.append(MIEDZIANE_NA_SREBRNE[n] if zmiana else n)
        flagi.append(zmiana)
    return nowe, flagi


def nazwa_nominalu(nominal: str, ascii_only=False) -> str:
    """'2zl' -> '2 zł', '50gr' -> '50 gr'."""
    if nominal.endswith("zl"):
        return nominal[:-2] + (" zl" if ascii_only else " zł")
    return nominal[:-2] + " gr"


def format_kwoty(grosze: int) -> str:
    return f"{grosze // 100},{grosze % 100:02d} zł"


def wykryj(model, sciezka: Path, conf: float, kolor: bool = True, prog: float = PROG_WZGLEDNY):
    """Zwraca obraz z ramkami i listę wykrytych nominałów.

    kolor=True włącza korektę 1/2/5 gr -> 10/20/50 gr po kolorze monety.
    Poprawione monety mają w opisie gwiazdkę, np. "20 gr* 0.74".
    """
    wynik = model.predict(str(sciezka), conf=conf, agnostic_nms=True, verbose=False)[0]
    ramki = wynik.boxes.xyxy.tolist()
    pewnosci = wynik.boxes.conf.tolist()
    # klasy modelu mają postać "2zl_przod" -> bierzemy sam nominał "2zl"
    nominaly = [model.names[int(c)].split("_")[0] for c in wynik.boxes.cls.tolist()]
    poprawione = [False] * len(nominaly)
    if kolor:
        hsv = cv2.cvtColor(wynik.orig_img, cv2.COLOR_BGR2HSV)
        nasycenia = [nasycenie_srodka(hsv, box) for box in ramki]
        nominaly, poprawione = popraw_kolorem(nominaly, nasycenia, prog)

    obraz = wynik.orig_img.copy()
    # małe zdjęcia powiększamy, żeby napisy były czytelne
    k = max(1.0, 900 / max(obraz.shape[:2]))
    if k > 1:
        obraz = cv2.resize(obraz, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    grubosc = max(2, round(max(obraz.shape[:2]) / 400))
    for box, nominal, pewnosc, popr in zip(ramki, nominaly, pewnosci, poprawione):
        x1, y1, x2, y2 = (int(v * k) for v in box)
        kolor_ramki = KOLORY[nominal]
        cv2.rectangle(obraz, (x1, y1), (x2, y2), kolor_ramki, grubosc)
        opis = f"{nazwa_nominalu(nominal, ascii_only=True)}{'*' if popr else ''} {pewnosc:.2f}"
        skala = grubosc * 0.3
        (w, h), _ = cv2.getTextSize(opis, cv2.FONT_HERSHEY_SIMPLEX, skala, grubosc)
        cv2.rectangle(obraz, (x1, max(0, y1 - h - 8)), (x1 + w + 6, y1), kolor_ramki, -1)
        cv2.putText(obraz, opis, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, skala,
                    (0, 0, 0), grubosc)
    return obraz, nominaly


def podsumowanie(nominaly):
    """Zwraca (lista linii konfiguracji, suma w groszach)."""
    licznik = Counter(nominaly)
    kolejnosc = sorted(licznik, key=lambda n: -WARTOSCI[n])  # od największego
    linie = [f"{licznik[n]} x {nazwa_nominalu(n)}" for n in kolejnosc]
    suma = sum(WARTOSCI[n] * k for n, k in licznik.items())
    return linie, suma


def pokaz(obraz, tytul, tekst):
    # pasek z sumą na dole obrazu
    h, w = obraz.shape[:2]
    skala = max(0.6, w / 1000)
    pasek = int(45 * skala)
    obraz = cv2.copyMakeBorder(obraz, 0, pasek, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(obraz, tekst, (10, h + int(pasek * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                skala, (255, 255, 255), max(1, int(skala * 2)))
    # zmniejsz, żeby zmieściło się na ekranie
    maks = 900
    if max(obraz.shape[:2]) > maks:
        k = maks / max(obraz.shape[:2])
        obraz = cv2.resize(obraz, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.imshow(tytul, obraz)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def wybierz_zdjecie(pliki):
    print("\nZdjęcia w folderze money_img:")
    for i, p in enumerate(pliki, 1):
        print(f"  {i:2d}. {p.name}")
    odp = input("\nPodaj nazwę pliku lub numer (q = koniec): ").strip().strip('"')
    if odp.lower() in {"q", "quit", "exit"}:
        return None
    if odp.isdigit() and 1 <= int(odp) <= len(pliki):
        return pliki[int(odp) - 1]
    for p in pliki:  # nazwa z rozszerzeniem lub bez
        if odp.lower() in {p.name.lower(), p.stem.lower()}:
            return p
    print(f"Nie ma pliku '{odp}' w money_img.")
    return False


def main():
    ap = argparse.ArgumentParser(description="Liczenie monet na zdjęciu")
    ap.add_argument("--conf", type=float, default=0.3, help="próg pewności (0-1)")
    ap.add_argument("--bez-koloru", action="store_true",
                    help="wyłącz korektę 1/2/5 gr -> 10/20/50 gr po kolorze")
    ap.add_argument("--prog-koloru", type=float, default=PROG_WZGLEDNY,
                    help=f"moneta szarsza niż ten ułamek najbardziej miedzianej = srebrna "
                         f"(domyślnie {PROG_WZGLEDNY})")
    ap.add_argument("--zapisz", action="store_true", help="zapisz wynik do folderu wyniki/")
    args = ap.parse_args()

    if not MODEL.exists():
        raise SystemExit(f"Brak modelu {MODEL}. Wytrenuj go (train.py) albo skopiuj best.pt.")
    FOLDER_ZDJEC.mkdir(exist_ok=True)
    model = YOLO(str(MODEL))

    while True:
        pliki = sorted(p for p in FOLDER_ZDJEC.iterdir() if p.suffix.lower() in ROZSZERZENIA)
        if not pliki:
            raise SystemExit("Folder money_img jest pusty. Wrzuć tam zdjęcia monet.")
        plik = wybierz_zdjecie(pliki)
        if plik is None:
            break
        if plik is False:
            continue

        obraz, nominaly = wykryj(model, plik, args.conf, kolor=not args.bez_koloru,
                                 prog=args.prog_koloru)
        linie, suma = podsumowanie(nominaly)

        print(f"\n=== {plik.name} ===")
        print(f"Wykryto monet: {len(nominaly)}")
        for linia in linie:
            print("  " + linia)
        print(f"RAZEM: {format_kwoty(suma)}")

        tekst = f"Monet: {len(nominaly)}   Razem: {format_kwoty(suma).replace('ł', 'l')}"
        if args.zapisz:
            (FOLDER / "wyniki").mkdir(exist_ok=True)
            cv2.imwrite(str(FOLDER / "wyniki" / plik.name), obraz)
        print("(zamknij okno dowolnym klawiszem)")
        pokaz(obraz, f"Counting money - {plik.name}", tekst)


if __name__ == "__main__":
    main()
