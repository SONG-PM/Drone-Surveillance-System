"""
Eğitim Betiği — YOLO11 military vehicle detection.

Kullanım:
    python src/train.py --config config/train_config.yaml
    python src/train.py --config config/train_config.yaml --epochs 2 --batch 4  # smoke test
    python src/train.py --config config/train_config.yaml --resume              # kaldığı yerden

Çıktılar runs/train/exp{N}/ altına yazılır:
    - weights/best.pt, last.pt
    - results.csv, results.png
    - confusion_matrix.png, PR_curve.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

# Repo root'u sys.path'e ekle (utils importu için)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.data_utils import verify_dataset_structure  # noqa: E402


def load_config(config_path: Path) -> dict:
    """YAML konfigürasyonunu yükle."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config bulunamadı: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO11 military detection training")
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "train_config.yaml",
        help="Eğitim config YAML dosyası",
    )
    # CLI override'ları — config'i değiştirmeden hızlı deney yapmak için
    p.add_argument("--epochs", type=int, default=None, help="Override: epochs")
    p.add_argument("--batch", type=int, default=None, help="Override: batch size")
    p.add_argument("--imgsz", type=int, default=None, help="Override: image size")
    p.add_argument("--device", type=str, default=None, help="Override: device (0, cpu, 0,1)")
    p.add_argument("--name", type=str, default=None, help="Override: run adı")
    p.add_argument("--resume", action="store_true", help="Son checkpoint'ten devam et")
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Veri seti yapısı kontrolünü atla",
    )
    return p.parse_args()


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """CLI argümanlarını config üzerine yaz."""
    overrides = {
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "name": args.name,
    }
    for key, val in overrides.items():
        if val is not None:
            cfg[key] = val
    if args.resume:
        cfg["resume"] = True
    return cfg


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)

    # Veri seti yapısı kontrolü — erken başarısızlık, geç hata yerine
    data_yaml = ROOT / cfg["data"]
    if not args.skip_verify:
        verify_dataset_structure(data_yaml)

    # Model
    model_name = cfg.pop("model")
    model = YOLO(model_name)

    # Eğitim
    print("=" * 60)
    print(f"Model:   {model_name}")
    print(f"Data:    {cfg['data']}")
    print(f"Epochs:  {cfg.get('epochs')}")
    print(f"Batch:   {cfg.get('batch')}")
    print(f"Device:  {cfg.get('device')}")
    print("=" * 60)

    results = model.train(**cfg)

    # Özet
    print("\n" + "=" * 60)
    print("Eğitim tamamlandı.")
    print(f"Çıktı dizini: {results.save_dir}")
    print(f"En iyi ağırlık: {Path(results.save_dir) / 'weights' / 'best.pt'}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
