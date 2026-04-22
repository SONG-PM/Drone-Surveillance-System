"""
Ek metrik ve analiz yardımcıları.

Ultralytics default metriklerin (mAP, P, R) ötesinde:
  - Sınıf bazlı dengesizlik analizi
  - Confidence dağılım analizi
  - FPS / inference time ölçümü
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path


def measure_inference_speed(
    model,
    source_images: list[Path],
    warmup: int = 5,
    imgsz: int = 640,
    device: str = "0",
) -> dict:
    """
    Gerçek zamanlı kullanım için FPS ölçümü.

    Üye 3 entegrasyon yaparken bu fonksiyonu kullanarak target
    donanımda gerçek FPS'i raporlayabilir.
    """
    if len(source_images) < warmup + 10:
        raise ValueError(f"En az {warmup + 10} görsel gerekli, {len(source_images)} verildi.")

    # Warmup
    for p in source_images[:warmup]:
        _ = model.predict(str(p), imgsz=imgsz, device=device, verbose=False)

    # Asıl ölçüm
    start = time.perf_counter()
    for p in source_images[warmup:]:
        _ = model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    elapsed = time.perf_counter() - start

    n = len(source_images) - warmup
    avg_ms = (elapsed / n) * 1000
    fps = n / elapsed

    return {
        "num_frames": n,
        "total_seconds": elapsed,
        "avg_ms_per_frame": avg_ms,
        "fps": fps,
    }


def class_imbalance_report(label_dir: Path, class_names: dict[int, str]) -> dict:
    """
    Sınıf dengesizlik analizi — eğitimden önce data augmentation
    veya weighted loss kararı için kritik.
    """
    counts: Counter = Counter()
    label_dir = Path(label_dir)
    for lbl in label_dir.glob("*.txt"):
        for line in lbl.read_text().splitlines():
            if not line.strip():
                continue
            try:
                cls_id = int(line.split()[0])
                counts[cls_id] += 1
            except (ValueError, IndexError):
                continue

    if not counts:
        return {"total": 0, "per_class": {}, "imbalance_ratio": 0.0}

    total = sum(counts.values())
    max_count = max(counts.values())
    min_count = min(counts.values()) if counts else 1

    per_class = {
        class_names.get(cid, f"class_{cid}"): {
            "count": cnt,
            "ratio": cnt / total,
        }
        for cid, cnt in sorted(counts.items())
    }

    return {
        "total": total,
        "per_class": per_class,
        "imbalance_ratio": max_count / max(min_count, 1),
    }


def print_imbalance_report(report: dict) -> None:
    """İnsan-okunabilir format."""
    print("\n" + "=" * 60)
    print("SINIF DENGESİZLİĞİ RAPORU")
    print("=" * 60)
    print(f"Toplam etiket: {report['total']}")
    print(f"Dengesizlik oranı (max/min): {report['imbalance_ratio']:.2f}x")
    if report["imbalance_ratio"] > 10:
        print("⚠  Yüksek dengesizlik — weighted loss veya oversampling düşünün.")
    print("\nSınıf bazlı:")
    for name, info in report["per_class"].items():
        bar = "█" * int(info["ratio"] * 50)
        print(f"  {name:<22s} {info['count']:>6d}  {info['ratio']*100:5.1f}%  {bar}")
    print("=" * 60 + "\n")
