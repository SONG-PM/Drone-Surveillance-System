"""
Veri seti yardımcı fonksiyonları.

Bu modül Üye 1 (Data Engineer) ile paylaşılan ortak alandır. Hem eğitim
betiği (src/train.py) hem de veri hazırlama betikleri (scripts/) buradan
fonksiyon çağırır.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml


def load_data_yaml(data_yaml: Path) -> dict:
    """data.yaml dosyasını yükle."""
    with Path(data_yaml).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(base: Path, rel: str) -> Path:
    """data.yaml içindeki göreceli yolu mutlak yola çevir."""
    p = Path(rel)
    return p if p.is_absolute() else (base.parent / rel).resolve()


def verify_dataset_structure(data_yaml: Path, strict: bool = False) -> dict:
    """
    Eğitim başlamadan önce veri seti yapısını doğrula.

    Kontroller:
      - data.yaml okunabilir mi
      - train / val klasörleri var mı
      - images ↔ labels eşleşmesi tam mı
      - label dosyaları YOLO formatında mı (5 kolon, normalized koordinat)
      - Sınıf id'leri data.yaml'daki 'nc' ile tutarlı mı

    Args:
        data_yaml: config/data.yaml yolu
        strict: True ise tek bir uyuşmazlıkta exception fırlatır

    Returns:
        Özet raporu (dict)
    """
    data_yaml = Path(data_yaml).resolve()
    cfg = load_data_yaml(data_yaml)

    dataset_root = data_yaml.parent / cfg.get("path", ".")
    dataset_root = dataset_root.resolve()
    nc = int(cfg["nc"])

    report: dict = {"splits": {}, "warnings": [], "errors": []}

    for split_key in ("train", "val"):
        split_rel = cfg.get(split_key)
        if split_rel is None:
            report["errors"].append(f"'{split_key}' tanımlı değil")
            continue

        img_dir = (dataset_root / split_rel).resolve()
        lbl_dir = Path(str(img_dir).replace("/images/", "/labels/"))

        if not img_dir.exists():
            report["errors"].append(f"{split_key} images klasörü yok: {img_dir}")
            continue
        if not lbl_dir.exists():
            report["errors"].append(f"{split_key} labels klasörü yok: {lbl_dir}")
            continue

        imgs = sorted(
            p for p in img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        lbls = sorted(p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt")

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        missing_labels = img_stems - lbl_stems
        orphan_labels = lbl_stems - img_stems

        # Sınıf dağılımı ve format kontrolü
        class_counts: Counter = Counter()
        bad_rows = 0
        for lbl in lbls:
            for line_no, line in enumerate(lbl.read_text().splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    bad_rows += 1
                    continue
                try:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    bad_rows += 1
                    continue
                if cls_id < 0 or cls_id >= nc:
                    report["warnings"].append(
                        f"{lbl.name}:{line_no} geçersiz class id {cls_id} (nc={nc})"
                    )
                if any(c < 0 or c > 1 for c in coords):
                    report["warnings"].append(
                        f"{lbl.name}:{line_no} normalize edilmemiş koordinat"
                    )
                class_counts[cls_id] += 1

        report["splits"][split_key] = {
            "images": len(imgs),
            "labels": len(lbls),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "class_counts": dict(class_counts),
            "bad_rows": bad_rows,
        }

        if missing_labels:
            report["warnings"].append(
                f"{split_key}: {len(missing_labels)} görselin etiketi yok"
            )

    # Özet yazdır
    print("\n" + "=" * 60)
    print("VERİ SETİ DOĞRULAMASI")
    print("=" * 60)
    for split, info in report["splits"].items():
        print(f"\n[{split}]")
        print(f"  images       : {info['images']}")
        print(f"  labels       : {info['labels']}")
        print(f"  missing_lbls : {info['missing_labels']}")
        print(f"  orphan_lbls  : {info['orphan_labels']}")
        print(f"  bad_rows     : {info['bad_rows']}")
        if info["class_counts"]:
            print("  class counts :")
            names = cfg.get("names", {})
            for cid, cnt in sorted(info["class_counts"].items()):
                name = names.get(cid, f"class_{cid}") if isinstance(names, dict) else str(cid)
                print(f"    {cid:>2} {name:<22s} {cnt}")

    if report["warnings"]:
        print(f"\n⚠  {len(report['warnings'])} uyarı")
        for w in report["warnings"][:10]:
            print(f"   - {w}")
        if len(report["warnings"]) > 10:
            print(f"   ... ve {len(report['warnings']) - 10} tane daha")

    if report["errors"]:
        print(f"\n❌ {len(report['errors'])} hata")
        for e in report["errors"]:
            print(f"   - {e}")
        if strict:
            raise RuntimeError("Veri seti doğrulama başarısız (strict mode).")

    print("=" * 60 + "\n")
    return report
