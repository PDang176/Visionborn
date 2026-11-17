from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.detection.base import BaseDetector, DetectedCard
from src.utils.config import get_config


class ClassicalDetector(BaseDetector):
    """Training-free classical computer vision card detector and rectifier.

    Pipeline:
      1. CLAHE on the LAB lightness channel to even out tabletop lighting.
      2. Gaussian blur + grayscale + Canny edge detection, plus a dilate/erode copy of the
         edges that bridges small gaps in card outlines.
      3. Contours from both edge maps, filtered by area (frame-size ratio), Lorcana aspect
         ratio (~63mm x 88mm -> ~0.716) and rectangularity, keeping the largest of any
         nested outlines.
      4. Corner ordering [TL, TR, BR, BL] (rotated for sideways cards) and a perspective
         warp of the full-resolution frame to upright dimensions (default 360x503).
    """

    # Step images edge_detection returns, in order
    STEP_NAMES = ["Original", "CLAHE normalized", "Gaussian blur", "Grayscale",
                  "Canny edges", "Dilate + erode", "Contours", "Bounds"]

    def __init__(
        self,
        camera_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        detect_width: Optional[int] = None,
    ) -> None:
        camera_cfg = camera_cfg or get_config().camera
        benchmark_cfg = benchmark_cfg or get_config().benchmark

        # Target rectified dimensions from camera.yaml (default 360 x 503)
        rect_cfg = camera_cfg["rectification"]
        self.target_width: int = int(rect_cfg["target_width"])
        self.target_height: int = int(rect_cfg["target_height"])
        self.card_aspect_ratio: float = float(rect_cfg["card_aspect_ratio"])

        # Classical hyperparameters from benchmark.yaml
        cls_cfg = benchmark_cfg["detectors"]["classical"]
        self.clahe_clip_limit: float = float(cls_cfg["clahe_clip_limit"])
        self.canny_low, self.canny_high = (int(t) for t in cls_cfg["canny_thresholds"])
        self.min_area_ratio: float = float(cls_cfg["min_contour_area_ratio"])
        self.aspect_ratio_tol: float = float(cls_cfg["aspect_ratio_tolerance"])
        self.clahe_tile_grid: Tuple[int, int] = (8, 8)
        self.blur_kernel: int = 5
        self.morph_kernel: int = 5
        # The photo's own frame can pass every shape check, so skip near-full-image boxes
        self.max_area_ratio: float = 0.9
        # Hull area / rotated-rect area a real card outline reaches (see _find_cards)
        self.min_rectangularity: float = 0.9

        # Finding cards doesn't need full resolution, but reading them does: with detect_width
        # the search runs on a copy that wide, while cards are still warped out of the
        # full-resolution frame for OCR
        self.detect_width = detect_width

        self._clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_tile_grid)
        self._dst_points = np.array(
            [
                [0, 0],
                [self.target_width - 1, 0],
                [self.target_width - 1, self.target_height - 1],
                [0, self.target_height - 1],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """Order 4 corner points consistently as [TL, TR, BR, BL]."""
        rect = np.zeros((4, 2), dtype=np.float32)

        # Top-left has smallest (x + y); bottom-right has largest (x + y)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        # Top-right has smallest (y - x); bottom-left has largest (y - x)
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def _warp_quad(self, frame: np.ndarray, box: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Warp a card's corners to an upright crop. Returns (crop, source corners used)."""
        src_pts = self._order_points(box)
        tl, tr, _, bl = src_pts

        # A card lying sideways (exerted, or a location) has its long edge across: start the
        # corners at its bottom-left so the warp also turns it 90 degrees clockwise
        if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
            src_pts = np.roll(src_pts, 1, axis=0)

        # Every card is warped to the same upright size, so downstream crops and descriptors
        # see a consistent scale no matter how far the card is from the camera
        matrix = cv2.getPerspectiveTransform(src_pts, self._dst_points)
        warped = cv2.warpPerspective(frame, matrix, (self.target_width, self.target_height))
        return warped, src_pts

    def _edge_pipeline(self, img: np.ndarray) -> Dict[str, np.ndarray]:
        """Lighting normalization through closed edges, keyed by step name."""
        # Normalize Lighting (CLAHE)
        l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
        l = self._clahe.apply(l)
        normalized = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        blurred = cv2.GaussianBlur(normalized, (self.blur_kernel, self.blur_kernel), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(gray, self.canny_low, self.canny_high)
        kernel = np.ones((self.morph_kernel, self.morph_kernel), np.uint8)
        closed = cv2.erode(cv2.dilate(edges, kernel, iterations=1), kernel, iterations=1)

        return {"normalized": normalized, "blurred": blurred, "gray": gray,
                "edges": edges, "closed": closed}

    def _find_cards(
        self, img: np.ndarray, edges: np.ndarray, closed: np.ndarray
    ) -> List[Tuple[np.ndarray, float, float]]:
        """Card outlines in `img` as (int box, area ratio, rectangularity), largest first."""
        # Find all contours, not just the outermost: a card whose outline touches another edge
        # (wood grain, the table's edge) merges into that shape's outer contour, but its own
        # outline still shows up as an inner one. The raw edges keep thin borders apart; the
        # closed edges bridge small gaps in an outline.
        contours = []
        for edge_map in (edges, closed):
            contours += cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]

        frame_area = img.shape[0] * img.shape[1]
        min_area = self.min_area_ratio * frame_area

        # Filter for card shape
        candidates = []
        for c in contours:
            # Cheap first pass: most contours are specks, and a rotated rect is never larger
            # than the upright bounding box
            _, _, bw, bh = cv2.boundingRect(c)
            if bw * bh < min_area:
                continue

            rect = cv2.minAreaRect(c)
            box = np.int32(cv2.boxPoints(rect))
            if len(box) != 4:
                continue

            w, h = rect[1]
            if w * h < min_area or w * h > self.max_area_ratio * frame_area:
                continue

            aspect_ratio = min(w, h) / max(w, h)
            if abs(aspect_ratio - self.card_aspect_ratio) > self.aspect_ratio_tol:
                continue

            # A card outline with small gaps at the corners traces along the edge line instead of
            # enclosing the card, so its own area is unreliable; its convex hull still fills the
            # rotated rect, while a merged blob of several cards does not.
            rectangularity = cv2.contourArea(cv2.convexHull(c)) / (w * h)
            if rectangularity < self.min_rectangularity:
                continue

            candidates.append((w * h, rect, box, rectangularity))

        # One card yields several nested outlines (card edge, inner edge of its border, ...), so
        # keep the largest and drop any candidate centered inside a card already kept
        cards = []
        for area, rect, box, rectangularity in sorted(candidates, key=lambda c: -c[0]):
            if any(cv2.pointPolygonTest(kept.astype(np.float32), rect[0], False) >= 0
                   for kept, _, _ in cards):
                continue
            cards.append((box, area / frame_area, rectangularity))
        return cards

    def edge_detection(
        self, frame: np.ndarray, detect_width: Optional[int] = None
    ) -> Tuple[List[np.ndarray], List[DetectedCard]]:
        """detect_and_rectify plus the intermediate images (see STEP_NAMES), for debugging.

        detect_width overrides the constructor's; the step images are at the search size.
        """
        detect_width = detect_width or self.detect_width
        scale = 1.0
        img = frame
        if detect_width and frame.shape[1] > detect_width:
            scale = detect_width / frame.shape[1]
            img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        steps = self._edge_pipeline(img)
        found = self._find_cards(img, steps["edges"], steps["closed"])

        img_contours, img_bounds = img.copy(), img.copy()
        detections = []
        for box, area_ratio, rectangularity in found:
            cv2.drawContours(img_contours, [box], -1, (0, 0, 255), 6)
            x, y, w, h = cv2.boundingRect(box)
            cv2.rectangle(img_bounds, (x, y), (x + w, y + h), (255, 0, 0), 3)

            # Straighten the card, cut from the full-resolution frame
            crop, quad = self._warp_quad(frame, box / scale)
            detections.append(DetectedCard(
                rectified_crop=crop,
                quad_points=quad,
                metadata={
                    # Upright bounding box (x, y, w, h) in full-resolution frame pixels
                    "bbox": (int(x / scale), int(y / scale), int(w / scale), int(h / scale)),
                    "area_ratio": area_ratio,
                    "rectangularity": rectangularity,
                },
            ))

        step_images = [img, steps["normalized"], steps["blurred"], steps["gray"],
                       steps["edges"], steps["closed"], img_contours, img_bounds]
        return step_images, detections

    def detect_and_rectify(self, frame: np.ndarray) -> List[DetectedCard]:
        """Detect cards in `frame` and warp each to 360x503 BGR, largest first."""
        if frame is None or frame.size == 0:
            return []
        return self.edge_detection(frame)[1]
