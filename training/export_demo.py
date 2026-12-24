"""Export both models and the repair prices to demo/, so the demo page can run them in the browser.

    pip install onnx onnxslim
    python training/export_demo.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ml import cost_engine  # noqa: E402
from app.ml.pipeline import DAMAGE_CLASSES, SEVERITY_CLASSES, load_severity  # noqa: E402

DEMO = ROOT / "demo"


def halve(source: Path, target: Path) -> None:
    """Store the weights as 16-bit numbers and turn them back into 32-bit when the page loads them."""
    model = onnx.load(source)
    casts = []
    for tensor in list(model.graph.initializer):
        if tensor.data_type == TensorProto.FLOAT and np.prod(tensor.dims) > 64:
            small = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), tensor.name + "_16")
            model.graph.initializer.remove(tensor)
            model.graph.initializer.append(small)
            casts.append(helper.make_node("Cast", [small.name], [tensor.name], to=TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def export(models: Path, demo: Path) -> None:
    demo.mkdir(exist_ok=True)
    exported = Path(YOLO(models / "yolov8_detector.pt").export(format="onnx", imgsz=640, opset=17, simplify=True))
    halve(exported, demo / "detector.onnx")
    exported.unlink()

    severity = load_severity(models / "severity.pt", exportable=True)
    raw = demo / "severity_raw.onnx"
    torch.onnx.export(torch.nn.Sequential(severity, torch.nn.Softmax(1)).eval(), (torch.zeros(1, 3, 224, 224),), raw,
                      input_names=["images"], output_names=["levels"], opset_version=17, dynamo=False)
    halve(raw, demo / "severity.onnx")
    raw.unlink()

    prices = {part: {level: cost_engine.COST_TABLE[part, level] for level in SEVERITY_CLASSES} for part in DAMAGE_CLASSES}
    countries = [{"name": cost_engine.COUNTRY_NAMES[c], "multiplier": m} for c, m in cost_engine.COUNTRY_MULTIPLIERS.items()]
    (demo / "prices.json").write_text(json.dumps(
        {"parts": DAMAGE_CLASSES, "levels": SEVERITY_CLASSES, "prices": prices, "countries": countries}, indent=1) + "\n")
    print({p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in sorted(demo.glob("*.onnx"))})


if __name__ == "__main__":
    export(ROOT / "models", DEMO)
    for name in ("results_detector.json", "results_severity.json"):
        shutil.copy(ROOT / "training" / name, DEMO / name)
