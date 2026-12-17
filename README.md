Wykrywa polskie monety na zdjęciu (YOLOv8), rozpoznaje nominał i liczy sumę.

## Uruchomienie

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Opcje: `--conf 0.5`, `--zapisz`, `--bez-koloru`.

## Pliki

- `main.py`: liczenie monet na zdjęciu z `money_img/`
- `train.py`: trening modelu
- `przygotuj_monety.py`: przygotowanie zbioru danych
- `model/best.pt`: wytrenowany model

## Wyniki

mAP50 na zbiorze testowym: 0,933.

Dane: counting PLN (Roboflow, CC BY 4.0)
