import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Trening YOLOv8 na monetach PLN")
    p.add_argument("--data", default="dane_monety/data.yaml", help="plik data.yaml zbioru")
    p.add_argument("--model", default="yolov8n.pt", help="model startowy (n = najmniejszy)")
    p.add_argument("--epochs", type=int, default=20, help="liczba epok")
    p.add_argument("--imgsz", type=int, default=640, help="rozmiar obrazu wejściowego")
    p.add_argument("--batch", type=int, default=8, help="zdjęć na krok (8 mieści się w 4 GB)")
    p.add_argument("--workers", type=int, default=2, help="wątki wczytujące dane")
    p.add_argument("--name", default="monety", help="nazwa folderu wyników w runs/")
    p.add_argument("--resume", action="store_true", help="wznów przerwany trening")
    return p.parse_args()


def main():
    args = parse_args()

    # GPU jeśli jest (CUDA), inaczej procesor.
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Urządzenie:", torch.cuda.get_device_name(0) if device == 0 else "CPU")

    runs = Path("runs").resolve()  # wyniki zawsze w ./runs/<nazwa>

    if args.resume:
        model = YOLO(runs / args.name / "weights" / "last.pt")
        model.train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=str(runs),
        name=args.name,
        exist_ok=True,
        patience=10,       # zatrzymaj, gdy przez 10 epok nie ma poprawy
        fliplr=0.0,        
        amp=True,          
        plots=True,       
        seed=0,
    )

    # Ocena na zbiorze testowym
    best = YOLO(runs / args.name / "weights" / "best.pt")
    m = best.val(data=args.data, split="test", imgsz=args.imgsz, device=device)
    print(f"Test: mAP50 = {m.box.map50:.3f}, mAP50-95 = {m.box.map:.3f}")


if __name__ == "__main__":
    main()
