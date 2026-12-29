"""
Vision Karts - dataset prepare + train (CPU friendly)

Run from the project root (same folder as main.py):
    python train_model.py
    python train_model.py --prepare-only
    python train_model.py --epochs 15 --imgsz 416
Output: trained-model/best.pt
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "product-image-dataset" / "dataset" / "dataset"
OUT = ROOT / "yolo_dataset"


def find_image(xml_path: Path):
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        p = xml_path.with_suffix(ext)
        if p.exists():
            return p
    return None


def prepare(val_ratio=0.2, seed=42):
    if not SRC.exists():
        raise SystemExit(f"Dataset folder not found: {SRC}")

    classes = sorted(d.name for d in SRC.iterdir() if d.is_dir())
    cls_id = {c: i for i, c in enumerate(classes)}

    samples = []
    for xml_path in sorted(SRC.rglob("*.xml")):
        img = find_image(xml_path)
        if img is None:
            continue
        samples.append((xml_path, img))

    random.Random(seed).shuffle(samples)
    n_val = max(1, int(len(samples) * val_ratio))
    splits = {"val": samples[:n_val], "train": samples[n_val:]}

    if OUT.exists():
        shutil.rmtree(OUT)
    for s in splits:
        (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)

    written = skipped = 0
    for split, items in splits.items():
        for xml_path, img_path in items:
            w, h = Image.open(img_path).size
            lines = []
            for obj in ET.parse(xml_path).getroot().iter("object"):
                name = obj.findtext("name", "").strip().lower()
                if name not in cls_id:
                    continue
                bb = obj.find("bndbox")
                x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
                y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(
                    f"{cls_id[name]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                    f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                )
            if not lines:
                skipped += 1
                continue
            stem = f"{xml_path.parent.name}_{xml_path.stem}"
            shutil.copy(img_path, OUT / "images" / split / f"{stem}{img_path.suffix.lower()}")
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            written += 1

    yaml_text = f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
    yaml_text += "".join(f"  {i}: {c}\n" for i, c in enumerate(classes))
    (OUT / "data.yaml").write_text(yaml_text)
    print(f"Classes: {classes}")
    print(f"Images written: {written} (train {len(splits['train'])}, val {len(splits['val'])}), skipped: {skipped}")
    return OUT / "data.yaml"


def train(data_yaml, epochs, imgsz, batch):
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")  # auto-downloads on first run (needs internet)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,  # safest on Windows
        project=str(ROOT / "runs"),
        name="vision_karts",
        exist_ok=True,
        patience=15,
    )
    best = ROOT / "runs" / "vision_karts" / "weights" / "best.pt"
    dest = ROOT / "trained-model" / "best.pt"
    dest.parent.mkdir(exist_ok=True)
    shutil.copy(best, dest)
    print(f"\nDone! Model saved to: {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()

    yaml_path = prepare()
    if not a.prepare_only:
        train(yaml_path, a.epochs, a.imgsz, a.batch)