"""Train the YOLOv8 damage detector and test it on photos that were kept apart from the start.

    python training/train_detector.py path/to/Car-Damage-Detection-1

The folder is the YOLOv8 export of https://universe.roboflow.com/capstone-nh0nc/car-damage-detection-t0g92 (CC BY 4.0).
Writes models/yolov8_detector.pt and training/results_detector.json. Takes about an hour on a Colab T4.
"""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def read_boxes(path: Path) -> list[str]:
    """Return one YOLO box per label line.

    The export mixes boxes and outlines in the same file. YOLO would read the box lines of such a file
    as outlines and train on wrong boxes, so every outline is turned into its enclosing box here.
    """
    boxes = []
    for line in path.read_text().splitlines() if path.exists() else []:
        kind, *numbers = line.split()
        values = np.clip([float(n) for n in numbers], 0, 1)
        if len(values) > 4:
            x, y = values[0::2], values[1::2]
            values = [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, x.max() - x.min(), y.max() - y.min()]
        if len(values) == 4 and min(values[2:]) > 0:
            boxes.append(f"{int(float(kind))} " + " ".join(f"{v:.6f}" for v in values))
    return sorted(set(boxes))


def fingerprint(path: Path) -> int:
    """A number that stays the same when a photo is resized or compressed again."""
    small = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def group_photos(images: list[Path]) -> list[list[Path]]:
    """Group copies of the same photo: same original file name, or nearly the same picture."""
    parent = list(range(len(images)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    names = {}
    for i, image in enumerate(images):
        parent[find(i)] = find(names.setdefault(image.name.split(".rf.")[0], i))
    prints = np.array([fingerprint(p) for p in images], dtype=np.uint64)
    bits = np.unpackbits(prints.view(np.uint8).reshape(-1, 8), axis=1)
    for i in range(len(images)):
        for j in np.flatnonzero((bits[i + 1 :] != bits[i]).sum(1) <= 4):
            parent[find(i)] = find(i + 1 + int(j))
    groups = defaultdict(list)
    for i, image in enumerate(images):
        groups[find(i)].append(image)
    return [sorted(g) for g in sorted(groups.values())]


def prepare(source: Path, target: Path) -> tuple[Path, dict]:
    """Write clean labels and a new split in which copies of one photo always stay together."""
    names = yaml.safe_load((source / "data.yaml").read_text())["names"]
    images = sorted(p for part in ("train", "valid", "test") for p in (source / part / "images").glob("*.jpg"))
    old_part = {p: p.parent.parent.name for p in images}
    groups = group_photos(images)
    leaked = sum(len({old_part[p] == "train" for p in g}) == 2 for g in groups)
    random.Random(42).shuffle(groups)
    cut = len(groups) // 10
    parts = {"test": groups[:cut], "val": groups[cut : 2 * cut], "train": groups[2 * cut :]}

    for folder in ("images", "labels"):
        shutil.rmtree(target / folder, ignore_errors=True)
    boxes = Counter()
    for part, members in parts.items():
        for folder in ("images", "labels"):
            (target / folder / part).mkdir(parents=True)
        for group in members:
            # One copy per photo is enough for a fair test. Training keeps every copy.
            for image in group if part == "train" else group[:1]:
                (target / "images" / part / image.name).symlink_to(image.resolve())
                lines = read_boxes(image.parent.parent / "labels" / f"{image.stem}.txt")
                (target / "labels" / part / f"{image.stem}.txt").write_text("\n".join(lines))
                boxes[part] += len(lines)
    config = target / "data.yaml"
    parts_config = {part: f"images/{part}" for part in ("train", "val", "test")}
    config.write_text(yaml.safe_dump({"path": str(target.resolve()), **parts_config, "names": names}))
    return config, {
        "photos": {part: len(list((target / "images" / part).iterdir())) for part in parts},
        "boxes": dict(boxes),
        "photos_in_both_training_and_test_of_the_original_split": leaked,
    }


def corners(box) -> tuple:
    x, y, w, h = box
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def overlap(a, b) -> float:
    a, b = corners(a), corners(b)
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    shared = max(w, 0) * max(h, 0)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def find_parts(model: YOLO, folder: Path, size: int) -> list[tuple[list, list]]:
    """Return (true parts, found parts) per photo. Found parts are (kind, confidence, box), surest first."""
    photos = []
    for image in sorted((folder.parent.parent / "images" / folder.name).iterdir()):
        true = [line.split() for line in (folder / f"{image.stem}.txt").read_text().splitlines()]
        found = model.predict(str(image), conf=0.05, iou=0.5, imgsz=size, rect=False, verbose=False)[0].boxes
        found = sorted(zip(found.cls.tolist(), found.conf.tolist(), found.xywhn.tolist()), key=lambda f: -f[1])
        photos.append(([(int(kind), [float(v) for v in box]) for kind, *box in true], found))
    return photos


def score(photos: list, confidence: float) -> dict:
    """Precision and recall when every part above `confidence` is shown, as the app does."""
    right = shown = total = 0
    for true, found in photos:
        left = list(true)
        total += len(true)
        for kind, sure, box in found:
            if sure < confidence:
                continue
            shown += 1
            best = max((t for t in left if t[0] == int(kind)), key=lambda t: overlap(t[1], box), default=None)
            if best and overlap(best[1], box) >= 0.5:
                right += 1
                left.remove(best)
    precision, recall = right / max(shown, 1), right / max(total, 1)
    return {"confidence": confidence, "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--work", type=Path, default=Path("detector_data"))
    parser.add_argument("--test-only", action="store_true", help="test models/yolov8_detector.pt without training")
    args = parser.parse_args()

    config, data = prepare(args.source, args.work)
    print(json.dumps(data, indent=2), flush=True)
    weights = ROOT / "models" / "yolov8_detector.pt"
    if not args.test_only:
        model = YOLO(args.model)
        model.train(data=str(config), epochs=args.epochs, imgsz=args.size, batch=args.batch, patience=20, cos_lr=True,
                    seed=0, project=str(args.work.resolve() / "runs"), name="detector", exist_ok=True, verbose=False,
                    plots=False)
        weights.parent.mkdir(exist_ok=True)
        shutil.copy(model.trainer.best, weights)

    model = YOLO(weights)
    test = model.val(data=str(config), split="test", imgsz=args.size, plots=False, verbose=False).box
    # Choose how sure the app must be on the validation photos, then measure that choice once on the test photos.
    labels = args.work / "labels"
    choices = [score(find_parts(model, labels / "val", args.size), c / 100) for c in range(10, 75, 5)]
    chosen = max(choices, key=lambda c: c["f1"])["confidence"]
    report = {
        "model": args.model, "image_size": args.size, "data": data,
        "test": {"map50": round(float(test.map50), 3), "map50_95": round(float(test.map), 3),
                 "precision": round(float(test.mp), 3), "recall": round(float(test.mr), 3)},
        "in_the_app": score(find_parts(model, labels / "test", args.size), chosen),
        "test_ap50_by_part": {model.names[int(c)]: round(float(a), 3) for c, a in zip(test.ap_class_index, test.ap50)},
    }
    (ROOT / "training" / "results_detector.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
