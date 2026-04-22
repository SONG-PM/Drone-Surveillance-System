"""
Çıkarım (inference) betiği.

Tek görsel, video dosyası, klasör veya RTSP stream üzerinde çalışır.
Bu betik Üye 3 (backend/entegrasyon) için giriş noktasıdır — drone video
akışını bağlarken `source` parametresine RTSP URL'i verilir.

Kullanım:
    # Tek görsel
    python src/predict.py --weights runs/train/exp/weights/best.pt --source test.jpg

    # Video
    python src/predict.py --weights best.pt --source video.mp4 --save

    # Klasör (toplu)
    python src/predict.py --weights best.pt --source data/test_images/

    # RTSP (drone/simülatör)
    python src/predict.py --weights best.pt --source rtsp://192.168.1.10:8554/stream

    # Webcam
    python src/predict.py --weights best.pt --source 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO11 inference")
    p.add_argument("--weights", type=Path, required=True, help="Model ağırlığı (.pt)")
    p.add_argument(
        "--source",
        type=str,
        required=True,
        help="Görsel/video/klasör/RTSP URL/webcam id (0)",
    )
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="Confidence eşiği")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU eşiği")
    p.add_argument("--device", type=str, default="0")
    p.add_argument(
        "--save",
        action="store_true",
        help="Annotated çıktıları diske kaydet",
    )
    p.add_argument(
        "--save-txt",
        action="store_true",
        help="Tespitleri YOLO formatında .txt olarak kaydet (Üye 3 için)",
    )
    p.add_argument(
        "--save-conf",
        action="store_true",
        help="--save-txt ile birlikte confidence skorlarını da yaz",
    )
    p.add_argument(
        "--show",
        action="store_true",
        help="Canlı görüntüyü pencerede göster (stream için)",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="Generator mode — büyük video/stream için bellek dostu",
    )
    p.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="Sadece belirli sınıf id'lerini filtrele (örn: --classes 0 3)",
    )
    p.add_argument("--project", type=str, default="runs/predict")
    p.add_argument("--name", type=str, default="exp")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Ağırlık bulunamadı: {args.weights}")

    # Source integer ise webcam (0, 1, ...) olarak geç
    source: str | int = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    model = YOLO(str(args.weights))

    print("=" * 60)
    print(f"Ağırlık: {args.weights}")
    print(f"Source:  {source}")
    print(f"Conf:    {args.conf}  |  IoU: {args.iou}")
    print("=" * 60)

    # Stream mode — RTSP ve büyük videolar için generator
    results = model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        show=args.show,
        stream=args.stream,
        classes=args.classes,
        project=args.project,
        name=args.name,
        verbose=False,
    )

    # Stream mode'da generator'u tüket
    if args.stream:
        total_detections = 0
        for i, r in enumerate(results):
            n = len(r.boxes) if r.boxes is not None else 0
            total_detections += n
            # Üye 3 entegrasyonu için hook noktası:
            #   r.boxes.xyxy   → bounding box koordinatları
            #   r.boxes.cls    → sınıf id'leri
            #   r.boxes.conf   → confidence skorları
            #   → burada mesajlaşma / alert tetikleme / log push yapılabilir
            if i % 30 == 0:
                print(f"[frame {i}] tespit sayısı: {n} | toplam: {total_detections}")
    else:
        total = sum(len(r.boxes) if r.boxes is not None else 0 for r in results)
        print(f"\nToplam tespit: {total}")
        if args.save and results:
            print(f"Çıktılar: {results[0].save_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
