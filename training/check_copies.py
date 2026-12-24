"""Check the severity result for near-copies: test photos that also appear resized or compressed in the training photos.

    python training/check_copies.py

Adds the accuracy without those photos to training/results_severity.json.
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ml.pipeline import load_severity  # noqa: E402
from train_detector import fingerprint  # noqa: E402
from train_severity import MEAN, SIZE, STD, find_photos  # noqa: E402

SAME = 4  # fingerprints have 64 bits; copies of one photo differ in very few


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="folder with the photos, instead of downloading them")
    args = parser.parse_args()
    if args.data is None:
        import kagglehub

        args.data = Path(kagglehub.dataset_download("prajwalbhamere/car-damage-severity-dataset"))

    training, test = find_photos(args.data)
    known = [fingerprint(path) for path, _ in training]
    model = load_severity(ROOT / "models" / "severity.pt")
    prepare = transforms.Compose([
        transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    copies, right_copies, right_others = 0, 0, 0
    for path, level in test:
        mine = fingerprint(path)
        copied = any(bin(mine ^ other).count("1") <= SAME for other in known)
        right = int(model(prepare(Image.open(path).convert("RGB"))[None]).argmax()) == level
        copies += copied
        right_copies += copied and right
        right_others += right and not copied
    others = len(test) - copies
    result = {
        "test_photos": len(test), "with_a_near_copy_in_training": copies,
        "accuracy_on_near_copies": round(right_copies / copies, 3) if copies else None,
        "accuracy_without_them": round(right_others / others, 3),
    }
    print(json.dumps(result, indent=2))
    path = ROOT / "training" / "results_severity.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "near_copies": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
