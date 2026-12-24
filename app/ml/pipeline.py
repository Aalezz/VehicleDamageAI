"""Photo -> damaged parts (YOLOv8) and severity (an image classifier) -> repair cost.

Both models are in `models/` and were trained with the scripts in `training/`:
    yolov8_detector.pt   finds the damaged parts
    severity.pt          rates the whole photo as minor, moderate or severe

If a file is missing, no analysis is done and the result says so.
DEMO_MODE=true returns sample results without loading torch, for tests and frontend work.
"""
from __future__ import annotations

import base64
import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import get_settings
from .cost_engine import estimate_cost

logger = logging.getLogger(__name__)
settings = get_settings()

DAMAGE_CLASSES = ["Bonnet", "Bumper", "Dickey", "Door", "Fender", "Light", "Windshield"]
SEVERITY_CLASSES = ["minor", "moderate", "severe"]

CLASS_COLORS = {
    0: (255, 99, 71), 1: (30, 144, 255), 2: (255, 165, 0), 3: (50, 205, 50),
    4: (186, 85, 211), 5: (255, 215, 0), 6: (0, 206, 209),
}


@dataclass
class PipelineResult:
    damages: list[dict] = field(default_factory=list)
    total_min: int = 0
    total_max: int = 0
    inference_ms: float = 0.0
    annotated_image: str | None = None
    gradcam_image: str | None = None
    model_source: str = "trained"
    warning: str | None = None


def load_severity(path, **options):
    """Build the severity model from the file written by training/train_severity.py."""
    import timm
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = timm.create_model(saved["model"], pretrained=False, num_classes=len(SEVERITY_CLASSES), **options)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["weights"].items()})
    return model.eval()


class DamagePipeline:
    """Thread-safe singleton pipeline. Models are lazy-loaded on first request."""

    _instance: "DamagePipeline | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._detector = None
        self._classifier = None
        self._gradcam = None
        self._device = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.model_source = "demo" if settings.demo_mode else "unloaded"

    @classmethod
    def get(cls) -> "DamagePipeline":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _ensure_loaded(self) -> None:
        with self._load_lock:
            if self.model_source == "trained":
                return
            detector_path = settings.models_dir / settings.detector_weights
            classifier_path = settings.models_dir / settings.classifier_weights
            missing = [path.name for path in (detector_path, classifier_path) if not path.exists()]
            if missing:
                logger.error("Model files missing in %s: %s", settings.models_dir, ", ".join(missing))
                self.model_source = "missing"
                return

            import torch
            from ultralytics import YOLO

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._detector = YOLO(str(detector_path))
            model = load_severity(classifier_path).to(self._device)
            self._classifier = model
            if settings.enable_gradcam:
                try:
                    from pytorch_grad_cam import GradCAM
                    last_layer = model.conv_head if hasattr(model, "conv_head") else model.stages[-1]
                    self._gradcam = GradCAM(model=model, target_layers=[last_layer])
                except ImportError as exc:
                    logger.warning("Grad-CAM unavailable: %s", exc)
            self.model_source = "trained"

    def _classify_severity(self, img_bgr: np.ndarray, explain: bool) -> tuple[str, float, np.ndarray | None]:
        """Rate the whole photo, the way the training photos were labelled."""
        import torch
        from PIL import Image

        small = Image.fromarray(img_bgr[:, :, ::-1]).resize((224, 224), Image.Resampling.BILINEAR)
        img = np.asarray(small, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(self._device)

        with torch.no_grad():
            probs = torch.softmax(self._classifier(tensor), dim=1)[0]
        idx = int(probs.argmax())

        overlay = None
        if explain and self._gradcam is not None:
            try:
                from pytorch_grad_cam.utils.image import show_cam_on_image
                overlay = show_cam_on_image(img, self._gradcam(input_tensor=tensor, targets=None)[0], use_rgb=True)
            except Exception as exc:
                logger.warning("Grad-CAM failed: %s", exc)
        return SEVERITY_CLASSES[idx], float(probs[idx]), overlay

    def assess(self, image_bytes: bytes, conf: float | None = None,
               include_images: bool = True, quality: str = "standard",
               cost_multiplier: float = 1.0) -> PipelineResult:
        """quality: 'standard' (free) or 'high' (paid) - high runs a larger input
        resolution plus test-time augmentation for better recall on small damage."""
        start = time.perf_counter()
        conf = conf or settings.default_confidence

        if settings.demo_mode:
            return self._demo_result(start, cost_multiplier)

        import cv2

        self._ensure_loaded()
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Could not decode image. Please upload a valid JPEG/PNG.")

        annotated = img_bgr.copy()
        result = PipelineResult(model_source=self.model_source)

        if self.model_source != "trained":
            result.warning = (
                "The damage models are not installed on this server, so the photo was not analysed. "
                "Put yolov8_detector.pt and severity.pt in the models/ folder."
            )
            if include_images:
                result.annotated_image = _b64_jpeg(annotated)
            result.inference_ms = round((time.perf_counter() - start) * 1000, 1)
            return result

        imgsz = 1280 if quality == "high" else 640
        augment = quality == "high"

        with self._infer_lock:
            yolo_out = self._detector(img_bgr, conf=conf, iou=0.5, imgsz=imgsz, rect=False,
                                      augment=augment, verbose=False)[0]

            severity, sev_conf, overlay = "", 0.0, None
            if len(yolo_out.boxes):
                severity, sev_conf, overlay = self._classify_severity(img_bgr, explain=include_images)

            for box in yolo_out.boxes:
                cls_id = int(box.cls[0])
                det_conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                dmg = DAMAGE_CLASSES[cls_id]
                cost = estimate_cost(dmg, severity, cost_multiplier)
                result.damages.append({
                    "damage_type": dmg,
                    "severity": severity,
                    "detection_confidence": round(det_conf, 3),
                    "severity_confidence": round(sev_conf, 3),
                    "box": [x1, y1, x2, y2],
                    **cost,
                })
                result.total_min += cost["cost_min"]
                result.total_max += cost["cost_max"]

                # Drawn relative to the photo's size, so it stays readable on large phone photos.
                scale = max(annotated.shape[:2]) / 1000
                color = CLASS_COLORS[cls_id][::-1]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(2, round(3 * scale)))
                cv2.putText(annotated, f"{dmg} {det_conf:.0%}", (x1 + 4, max(y1 - round(8 * scale), round(24 * scale))),
                            cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 0.8 * scale), color, max(1, round(2 * scale)))

        if include_images:
            result.annotated_image = _b64_jpeg(annotated)
            if overlay is not None:
                result.gradcam_image = _b64_jpeg(cv2.cvtColor(cv2.resize(overlay, (448, 448)), cv2.COLOR_RGB2BGR))

        result.inference_ms = round((time.perf_counter() - start) * 1000, 1)
        return result

    def _demo_result(self, start: float, mult: float = 1.0) -> PipelineResult:
        damages = [
            {"damage_type": "Door", "severity": "moderate", "detection_confidence": 0.91,
             "severity_confidence": 0.87, "box": [120, 200, 420, 480], **estimate_cost("Door", "moderate", mult)},
            {"damage_type": "Light", "severity": "severe", "detection_confidence": 0.88,
             "severity_confidence": 0.91, "box": [500, 300, 640, 400], **estimate_cost("Light", "severe", mult)},
        ]
        return PipelineResult(
            damages=damages,
            total_min=sum(d["cost_min"] for d in damages),
            total_max=sum(d["cost_max"] for d in damages),
            inference_ms=round((time.perf_counter() - start) * 1000, 1),
            model_source="demo",
        )


def _b64_jpeg(img_bgr: np.ndarray) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""
