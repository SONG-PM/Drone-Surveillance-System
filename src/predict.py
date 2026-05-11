"""
Çıkarım (inference) betiği.

Tek görsel, video dosyası, klasör veya RTSP stream üzerinde çalışır.
Bu betik Üye 3 (backend/entegrasyon) için giriş noktasıdır — drone video
akışını bağlarken source parametresine RTSP URL'i verilir.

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
import time
from datetime import datetime
from pathlib import Path
import cv2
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

    # DİKKAT: predict yerine track kullanıyoruz ve persist=True ekliyoruz.
    # Bu sayede model frame'ler arası nesnelere ID atayarak takip eder.
    results = model.track(
        source=source,
        persist=True,  # Objelerin ID'lerinin korunmasını sağlar
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        show=False,
        stream=args.stream,
        classes=args.classes,
        project=args.project,
        name=args.name,
        verbose=False,
    )

    # Zaman takibi için sözlükler
    object_start_times = {}
    object_last_seen = {}
    CLEANUP_THRESHOLD = 5.0  # 5 saniye boyunca görülmeyen objeyi hafızadan sil

    # Stream mode veya standart mod için iterasyon
    total_detections = 0
    for i, r in enumerate(results):
        n = len(r.boxes) if r.boxes is not None else 0
        total_detections += n
        
        current_time_sec = time.time()
        current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # YOLO'nun standart kutularını çizdiği resmi alıyoruz
        annotated_frame = r.plot() 

        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            track_ids = r.boxes.id.int().cpu().tolist()
            class_ids = r.boxes.cls.int().cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()

            for box, track_id, class_id, conf in zip(boxes, track_ids, class_ids, confs):
                x1, y1, x2, y2 = map(int, box)
                class_name = model.names[class_id]

                if track_id not in object_start_times:
                    object_start_times[track_id] = current_time_sec
                
                object_last_seen[track_id] = current_time_sec
                time_on_screen = current_time_sec - object_start_times[track_id]

                # --- OPENCV İLE EKRANA YAZDIRMA İŞLEMİ ---
                # Yazdırılacak metin: ID ve Süre
                custom_text = f"ID: {track_id} | Sure: {time_on_screen:.1f}s"
                
                # Metni kutunun hemen üzerine (y1 - 10) sarı renkte (0, 255, 255) yazdır
                cv2.putText(annotated_frame, custom_text, (x1, max(20, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                # -----------------------------------------

                print(f"[{current_time_str}] Obje: {class_name: <10} (ID: {track_id: <3}) | "
                      f"Kutu: ({x1: >4}, {y1: >4}) - ({x2: >4}, {y2: >4}) | "
                      f"Güven: {conf:.2f} | "
                      f"Süre: {time_on_screen:.2f} sn")

        # --- CANLI PENCEREYİ GÖSTER ---
        if args.show:
            cv2.imshow("Askeri Drone Takip Sistemi", annotated_frame)
            # 'q' tuşuna basılırsa çık
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    if not args.stream:
        print(f"\nToplam tespit: {total_detections}")
        # Not: Generator tüketildiği için results[0] burada çalışmayabilir. 
        # Kayıt dizinini modelin kendisinden veya args.project'ten alabiliriz.
        if args.save:
            print(f"Çıktılar '{args.project}/{args.name}' klasörüne kaydedildi.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())