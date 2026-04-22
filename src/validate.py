"""
Validation / değerlendirme betiği.

Eğitimden sonra (veya eğitim sırasında paralel olarak) modelin test/val
setindeki performansını ölçer. mAP@0.5, mAP@0.5:0.95, precision, recall,
per-class metrikler ve confusion matrix çıktısı verir.

Kullanım:
    python src/validate.py --weights runs/train/exp/weights/best.pt
    python src/validate.py --weights runs/train/exp/weights/best.pt --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO11 model validation")
    p.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Değerlendirilecek model ağırlığı (.pt dosyası)",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "config" / "data.yaml",
        help="Veri seti konfigürasyon dosyası",
    )
    p.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Hangi split üzerinde değerlendirilsin",
    )
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--conf", type=float, default=0.001, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold")
    p.add_argument(
        "--save-json",
        action="store_true",
        help="COCO formatında JSON çıktı üret (harici analiz için)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Ağırlık dosyası bulunamadı: {args.weights}")

    model = YOLO(str(args.weights))

    print("=" * 60)
    print(f"Ağırlık:  {args.weights}")
    print(f"Veri:     {args.data}")
    print(f"Split:    {args.split}")
    print("=" * 60)

    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        save_json=args.save_json,
        plots=True,
    )

    # Özet çıktı
    print("\n" + "=" * 60)
    print("GENEL SONUÇLAR")
    print("=" * 60)
    print(f"mAP@0.5       : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95  : {metrics.box.map:.4f}")
    print(f"Precision     : {metrics.box.mp:.4f}")
    print(f"Recall        : {metrics.box.mr:.4f}")

    # Per-class detay
    print("\n" + "=" * 60)
    print("SINIF BAZLI mAP@0.5")
    print("=" * 60)
    class_names = model.names
    for i, ap50 in enumerate(metrics.box.ap50):
        name = class_names.get(i, f"class_{i}")
        print(f"  {name:<20s}: {ap50:.4f}")

    print(f"\nÇıktı dizini: {metrics.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
