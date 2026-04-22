"""
Pre-trained YOLO11 ağırlığını weights/ altına indir.

Kullanım:
    python scripts/download_weights.py                    # yolo11n (default)
    python scripts/download_weights.py --model yolo11s
    python scripts/download_weights.py --model yolo11n yolo11s  # çoklu

Küçükten büyüğe: yolo11n < yolo11s < yolo11m < yolo11l < yolo11x
Başlangıç önerisi: n (hız için) → mAP yetersizse s veya m.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"


def download(model_name: str) -> Path:
    """ultralytics otomatik indirir; biz weights/ altına taşıyoruz."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    target = WEIGHTS_DIR / f"{model_name}.pt"

    if target.exists():
        print(f"✓ Zaten mevcut: {target}")
        return target

    print(f"↓ İndiriliyor: {model_name} ...")
    # YOLO instance oluşturmak ağırlığı ultralytics cache'ine indirir
    model = YOLO(f"{model_name}.pt")
    # ckpt_path ultralytics cache dizinindedir; kopyala
    source_path = Path(model.ckpt_path) if hasattr(model, "ckpt_path") else None
    if source_path and source_path.exists():
        shutil.copy(source_path, target)
    else:
        # Fallback: cwd'de oluşmuş olabilir
        cwd_pt = Path.cwd() / f"{model_name}.pt"
        if cwd_pt.exists():
            shutil.move(str(cwd_pt), target)

    if target.exists():
        print(f"✓ Kaydedildi: {target}")
    else:
        print(f"⚠  İndirme tamamlandı ancak weights/ altına kopyalanamadı.")
    return target


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        nargs="+",
        default=["yolo11n"],
        choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"],
    )
    args = p.parse_args()

    for name in args.model:
        download(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
