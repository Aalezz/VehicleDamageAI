"""Train the severity model on photos that people labelled as minor, moderate or severe damage.

    python training/train_severity.py

Trains a few small models, keeps the one with the best validation score and tests only that one.
Downloads https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset (no account needed).
Writes models/severity.pt and training/results_severity.json. Takes about 15 minutes on a Colab T4.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import timm
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ["minor", "moderate", "severe"]
MODELS = ["tf_efficientnetv2_b0.in1k", "convnext_nano.in12k_ft_in1k", "tiny_vit_11m_224.dist_in22k_ft_in1k"]
SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find_photos(folder: Path) -> tuple[list, list]:
    """Return (training, test) as lists of (path, level). A photo in both parts is removed from training."""
    parts = {"training": {}, "validation": {}}
    for path in sorted(folder.rglob("*")):
        level = next((i for i, name in enumerate(LEVELS) if name in path.parent.name.lower()), None)
        part = next((p for p in parts if p in str(path.parent).lower()), None)
        if level is None or part is None or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        parts[part].setdefault(hashlib.md5(path.read_bytes()).hexdigest(), (path, level))
    training = [item for key, item in parts["training"].items() if key not in parts["validation"]]
    return training, list(parts["validation"].values())


class Photos(Dataset):
    """Keeps small copies in memory, because opening the originals every epoch is slower than training."""

    def __init__(self, items: list, transform):
        self.transform, self.items = transform, []
        for path, level in items:
            photo = Image.open(path).convert("RGB")
            photo.thumbnail((640, 640))
            self.items.append((photo, level))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        photo, level = self.items[i]
        return self.transform(photo), level


@torch.no_grad()
def predict(model, loader) -> tuple[list[int], list[int]]:
    model.eval()
    truths, predictions = [], []
    for images, levels in loader:
        truths += levels.tolist()
        predictions += model(images.to(DEVICE)).argmax(1).tolist()
    return truths, predictions


def fit(name: str, pretrained: bool, epochs: int, train_loader, validation_loader) -> tuple[float, int, dict]:
    """Return the best validation macro F1, its epoch and the weights at that epoch."""
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=pretrained, num_classes=len(LEVELS), drop_rate=0.3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-4, total_steps=epochs * len(train_loader))
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)
    best = (-1.0, 0, {})
    for epoch in range(1, epochs + 1):
        model.train()
        for images, levels in train_loader:
            loss_function(model(images.to(DEVICE)), levels.to(DEVICE)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        score = f1_score(*predict(model, validation_loader), average="macro")
        print(f"{name} epoch {epoch}: validation macro F1 {score:.3f}", flush=True)
        if score > best[0]:
            best = (score, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="folder with the photos, instead of downloading them")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--not-pretrained", action="store_true", help="for quick tests without a download")
    args = parser.parse_args()
    random.seed(0)
    if args.data is None:
        import kagglehub

        args.data = Path(kagglehub.dataset_download("prajwalbhamere/car-damage-severity-dataset"))

    training, test = find_photos(args.data)
    training, validation = train_test_split(training, test_size=0.15, stratify=[y for _, y in training], random_state=0)
    final = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    varied = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.7, 1)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
        transforms.ColorJitter(0.3, 0.3, 0.2), *final, transforms.RandomErasing(0.2),
    ])
    plain = transforms.Compose([transforms.Resize((SIZE, SIZE)), *final])
    train_loader = DataLoader(Photos(training, varied), 32, shuffle=True, num_workers=2, drop_last=True)
    validation_loader = DataLoader(Photos(validation, plain), 64)
    test_loader = DataLoader(Photos(test, plain), 64)

    runs = {name: fit(name, not args.not_pretrained, args.epochs, train_loader, validation_loader) for name in args.models}
    chosen = max(runs, key=lambda name: runs[name][0])
    _, best_epoch, weights = runs[chosen]
    model = timm.create_model(chosen, pretrained=False, num_classes=len(LEVELS)).to(DEVICE)
    model.load_state_dict(weights)
    truths, predictions = predict(model, test_loader)
    counts = Counter(truths)
    report = {
        "model": chosen, "best_epoch": best_epoch,
        "validation_macro_f1": {name: round(score, 3) for name, (score, _, _) in runs.items()},
        "photos": {"train": len(training), "validation": len(validation), "test": len(test)},
        "test": {
            "accuracy": round(sum(t == p for t, p in zip(truths, predictions)) / len(truths), 3),
            "macro_f1": round(f1_score(truths, predictions, average="macro"), 3),
            "always_most_common_accuracy": round(max(counts.values()) / len(truths), 3),
            "minor_called_severe_or_severe_called_minor": sum(abs(t - p) == 2 for t, p in zip(truths, predictions)),
        },
        "confusion_matrix": {"rows": "true", "columns": "predicted", "levels": LEVELS,
                             "counts": confusion_matrix(truths, predictions, labels=[0, 1, 2]).tolist()},
    }
    (ROOT / "models").mkdir(exist_ok=True)
    half = {k: v.half() if v.is_floating_point() else v for k, v in weights.items()}
    torch.save({"model": chosen, "weights": half}, ROOT / "models" / "severity.pt")
    (ROOT / "training" / "results_severity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
