from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from ultralytics import YOLO

from src.detection.base import BaseDetector, DetectedCard, warp_card
from src.detection.occlusion import mask_overlapping_cards
from src.utils.config import ROOT_DIR, get_config
from src.utils.device import get_device, supports_fp16


class YOLOOBBDetector(BaseDetector):
    """Learned card detector: a YOLO oriented-bounding-box model plus perspective rectification.

    Pipeline:
      1. YOLO-OBB inference with models/best.pt (paths.yaml's models.yolo_obb_weights, written
         by scripts/02c_train_yolo_obb.py) at benchmark.yaml's imgsz,
         confidence and NMS IoU thresholds, on benchmark.yaml's runtime device.
      2. Each box's 4 corners (full-resolution frame pixels) ordered [TL, TR, BR, BL], rotated
         for sideways cards, and warped to the same upright size as the classical detector
         (default 360x503), so identifiers see identical crops from either detector.
      3. Occlusion masking (benchmark.yaml detectors.mask_overlaps): where two cards overlap,
         the one underneath gets the top card's area filled in its crop (src/detection/occlusion.py).
    """

    def __init__(
        self,
        paths_cfg: Optional[Dict[str, Any]] = None,
        camera_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
    ) -> None:
        paths_cfg = paths_cfg or get_config().paths
        camera_cfg = camera_cfg or get_config().camera
        benchmark_cfg = benchmark_cfg or get_config().benchmark

        rect_cfg = camera_cfg["rectification"]
        self.target_width: int = int(rect_cfg["target_width"])
        self.target_height: int = int(rect_cfg["target_height"])

        yolo_cfg = benchmark_cfg["detectors"]["yolo_obb"]
        self.conf_threshold: float = float(yolo_cfg["conf_threshold"])
        self.iou_threshold: float = float(yolo_cfg["iou_threshold"])
        self.imgsz: int = int(yolo_cfg["imgsz"])
        self.mask_overlaps: bool = bool(benchmark_cfg["detectors"].get("mask_overlaps", True))

        runtime = benchmark_cfg["runtime"]
        self.device = get_device(device or str(runtime["device"]))
        self.use_fp16 = bool(runtime["use_fp16"]) and supports_fp16(self.device)

        weights = ROOT_DIR / paths_cfg["models"]["yolo_obb_weights"]  # absolute paths pass through
        if not weights.exists():
            raise FileNotFoundError(f"YOLO-OBB weights not found: '{weights}'")
        self.model = YOLO(str(weights), task="obb")
        self.class_names: Dict[int, str] = dict(self.model.names)

    def detect_and_rectify(self, frame: np.ndarray) -> List[DetectedCard]:
        """Detect cards in `frame` and warp each to 360x503 BGR, most confident first."""
        if frame is None or frame.size == 0:
            return []

        # Ultralytics takes a numpy frame as BGR, like OpenCV, and letterboxes it to imgsz itself;
        # returned coordinates are already scaled back to the full-resolution frame
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device.type,
            quantize=16 if self.use_fp16 else 32,
            verbose=False,
        )[0]

        obb = result.obb
        if obb is None or len(obb) == 0:
            return []

        corners = obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2) frame pixels
        xywhr = obb.xywhr.cpu().numpy()        # (N, 5) center, size, rotation in radians
        confs = obb.conf.cpu().numpy()
        classes = obb.cls.cpu().numpy().astype(int)

        detections = []
        for i in np.argsort(-confs):
            # Straighten the card, cut from the full-resolution frame
            try:
                crop, quad = warp_card(frame, corners[i], self.target_width, self.target_height)
            except ValueError:
                continue  # a collapsed box has nothing to warp
            # Upright bounding box, clipped: a card at the frame's edge gets corners outside it
            h, w = frame.shape[:2]
            x0, y0 = np.clip(corners[i].min(axis=0), 0, (w, h))
            x1, y1 = np.clip(corners[i].max(axis=0), 0, (w, h))
            detections.append(DetectedCard(
                rectified_crop=crop,
                quad_points=quad,
                confidence=float(confs[i]),
                metadata={
                    # (x, y, w, h) in full-resolution frame pixels
                    "bbox": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                    "obb_xywhr": tuple(float(v) for v in xywhr[i]),
                    "angle_deg": float(np.degrees(xywhr[i][4])),
                    "class_id": int(classes[i]),
                    "class_name": self.class_names.get(int(classes[i]), str(classes[i])),
                },
            ))
        if self.mask_overlaps:
            mask_overlapping_cards(frame, detections)
        return detections
