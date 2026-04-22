"""
Veri seti hazırlama — Üye 1'in giriş noktası.

İki mod destekler:
  1. --from-roboflow  : Roboflow YOLO11 export zip'inden yapıyı kopyala
                        (YOLOv8 export de aynı formatta, ikisi de çalışır)
  2. --split          : Tek klasördeki görsel+label'ı train/val/test'e böl

Kullanım:
    # Roboflow export'u düzenle (zip açıldıktan sonra)
    python scripts/prepare_dataset.py --from-roboflow /path/to/roboflow_export

    # Düz klasörü böl (80/10/10)
    python scripts/prepare_dataset.py --split /path/to/raw_data \\
        --train-ratio 0.8 --val-ratio 0.1
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def ensure_processed_structure() -> None:
    """data/processed/{images,labels}/{train,val,test} yapısını oluştur."""
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (PROCESSED / sub / split).mkdir(parents=True, exist_ok=True)


def from_roboflow(src: Path) -> None:
    """
    Roboflow YOLO11/YOLOv8 export formatı zaten doğru yapıda geliyor. Biz sadece
    data/processed/ altına kopyalıyoruz ki data.yaml path'i çalışsın.
    """
    ensure_processed_structure()
    for split in ("train", "valid", "val", "test"):
        src_img = src / split / "images"
        src_lbl = src / split / "labels"
        if not src_img.exists():
            continue

        # Roboflow 'valid' adını kullanır, biz 'val' istiyoruz
        target_split = "val" if split == "valid" else split
        dst_img = PROCESSED / "images" / target_split
        dst_lbl = PROCESSED / "labels" / target_split

        count = 0
        for p in src_img.iterdir():
            if p.suffix.lower() in IMG_EXTS:
                shutil.copy(p, dst_img / p.name)
                count += 1
        for p in src_lbl.iterdir():
            if p.suffix.lower() == ".txt":
                shutil.copy(p, dst_lbl / p.name)

        print(f"  {split:>5s} → {target_split:<5s}: {count} görsel kopyalandı")


def split_flat_directory(
    src: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> None:
    """
    Düz klasördeki görsel+label çiftlerini random olarak train/val/test'e böl.

    Beklenen yapı:
        src/
          images/*.jpg
          labels/*.txt
    """
    if not (0 < train_ratio < 1) or not (0 <= val_ratio < 1):
        raise ValueError("Oranlar 0-1 arası olmalı.")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train + val < 1 olmalı (test için yer kalmalı).")

    img_dir = src / "images"
    lbl_dir = src / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"{src} altında images/ ve labels/ bulunamadı.")

    ensure_processed_structure()

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    random.Random(seed).shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    for split, items in splits.items():
        for img_path in items:
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            shutil.copy(img_path, PROCESSED / "images" / split / img_path.name)
            if lbl_path.exists():
                shutil.copy(lbl_path, PROCESSED / "labels" / split / lbl_path.name)
        print(f"  {split:<5s}: {len(items)} görsel")


def main() -> int:
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-roboflow", type=Path, metavar="DIR")
    mode.add_argument("--split", type=Path, metavar="DIR")

    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    print("=" * 60)
    if args.from_roboflow:
        print(f"Roboflow export: {args.from_roboflow}")
        print("=" * 60)
        from_roboflow(args.from_roboflow)
    else:
        print(f"Flat dizin split: {args.split}")
        print(f"train={args.train_ratio}  val={args.val_ratio}  "
              f"test={1 - args.train_ratio - args.val_ratio:.2f}")
        print("=" * 60)
        split_flat_directory(args.split, args.train_ratio, args.val_ratio, args.seed)

    print(f"\n✓ Çıktı: {PROCESSED}")
    print("Sonraki adım: python src/train.py --config config/train_config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
