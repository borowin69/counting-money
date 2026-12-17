
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

# Nominały monet w groszach. Kolejność wyznacza numery klas w nowym zbiorze.
MONETY = {
    "1gr": 1, "2gr": 2, "5gr": 5, "10gr": 10, "20gr": 20, "50gr": 50,
    "1zl": 100, "2zl": 200, "5zl": 500,
}
STRONY = ["przod", "tyl"]
NOWE_KLASY = [f"{m}_{s}" for m in MONETY for s in STRONY]


def main(wejscie: Path, wyjscie: Path) -> None:
    with open(wejscie / "data.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    stare = cfg["names"]
    if isinstance(stare, dict):
        stare = [stare[k] for k in sorted(stare)]
    mapa = {i: NOWE_KLASY.index(n) for i, n in enumerate(stare) if n in NOWE_KLASY}
    print("Klasy monet znalezione w eksporcie:", len(mapa), "z", len(NOWE_KLASY))

    licznik, zdjecia = Counter(), Counter()
    for split in ["train", "valid", "test"]:
        img_dir, lbl_dir = wejscie / split / "images", wejscie / split / "labels"
        if not img_dir.is_dir():
            continue
        (wyjscie / split / "images").mkdir(parents=True, exist_ok=True)
        (wyjscie / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in img_dir.iterdir():
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue
            nowe = []
            for linia in lbl.read_text().splitlines():
                cz = linia.split()
                if cz and int(cz[0]) in mapa:
                    k = mapa[int(cz[0])]
                    nowe.append(" ".join([str(k)] + cz[1:]))
                    licznik[NOWE_KLASY[k]] += 1
            if not nowe:
                continue
            shutil.copy2(img, wyjscie / split / "images" / img.name)
            (wyjscie / split / "labels" / lbl.name).write_text("\n".join(nowe) + "\n")
            zdjecia[split] += 1

    data = {
        "path": str(wyjscie.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: n for i, n in enumerate(NOWE_KLASY)},
    }
    with open(wyjscie / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    raport = ["# Raport zbioru monet", "", "Zdjęcia: " + ", ".join(f"{s}={n}" for s, n in zdjecia.items()), "",
              "| klasa | obiektów |", "|---|---|"]
    raport += [f"| {k} | {licznik[k]} |" for k in NOWE_KLASY]
    braki = [k for k in NOWE_KLASY if licznik[k] < 100]
    raport += ["", "Klasy z mniej niż 100 obiektami (warto dorobić zdjęcia): " + (", ".join(braki) or "brak")]
    (wyjscie / "RAPORT.md").write_text("\n".join(raport) + "\n", encoding="utf-8")
    print("\n".join(raport))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
