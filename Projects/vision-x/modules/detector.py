import time
from collections import Counter
from typing import Dict, Any, Tuple, Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

BOX_COLORS_BGR = [
    (212, 182, 6),    # Cyan
    (235, 99, 37),    # Electric Blue
    (246, 92, 139),   # Purple
    (129, 185, 16),   # Emerald
    (11, 158, 245),   # Amber
    (153, 72, 236),   # Pink
]


def load_yolo_model(model_name: str = "yolov8n.pt") -> YOLO:
    """Load and return a pretrained Ultralytics YOLO model."""
    return YOLO(model_name)


def validate_and_prepare_image(uploaded_file) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Validate an uploaded file or camera frame and convert it to an RGB NumPy array."""
    if uploaded_file is None:
        return None, "No image provided. Please upload a valid JPG, JPEG, or PNG file."

    try:
        image = Image.open(uploaded_file).convert("RGB")
        rgb_array = np.array(image)
        if rgb_array.size == 0 or rgb_array.ndim != 3:
            return None, "The uploaded image appears to be empty or corrupted."
        return rgb_array, None
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "Invalid image file. Please upload a valid JPG, JPEG, or PNG image."


def _get_box_color(class_id: int) -> Tuple[int, int, int]:
    return BOX_COLORS_BGR[class_id % len(BOX_COLORS_BGR)]


def run_detection(
    model: YOLO,
    rgb_image: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    show_confidence: bool = True,
    box_thickness: int = 2,
    source: str = "image_upload",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run YOLOv8 inference and return (annotated_rgb_image, detection_payload)."""
    if rgb_image is None or rgb_image.size == 0:
        raise ValueError("Cannot run detection on an empty image.")

    start_time = time.perf_counter()

    results = model.predict(
        source=rgb_image,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

    annotated_bgr = cv2.cvtColor(rgb_image.copy(), cv2.COLOR_RGB2BGR)
    detections = []
    label_list = []

    result = results[0]
    names = result.names

    if result.boxes is not None and len(result.boxes) > 0:
        for idx, box in enumerate(result.boxes, start=1):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            label = names.get(cls_id, f"class_{cls_id}")

            color = _get_box_color(cls_id)
            cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, box_thickness)

            text = f"{label} {conf * 100:.1f}%" if show_confidence else label
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.45, min(0.85, rgb_image.shape[1] / 1200))
            thickness = max(1, box_thickness - 1)
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

            tag_y1 = max(0, y1 - th - baseline - 6)
            tag_y2 = y1 if y1 - th - baseline - 6 >= 0 else y1 + th + baseline + 6
            cv2.rectangle(annotated_bgr, (x1, tag_y1), (x1 + tw + 8, tag_y2), color, -1)

            text_y = y1 - 4 if y1 - th - baseline - 6 >= 0 else y1 + th + 2
            cv2.putText(
                annotated_bgr,
                text,
                (x1 + 4, text_y),
                font,
                font_scale,
                (10, 12, 20),
                thickness,
                cv2.LINE_AA,
            )

            label_list.append(label)
            detections.append(
                {
                    "id": idx,
                    "label": label,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                }
            )

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    category_counts = dict(Counter(label_list))

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "latency_ms": latency_ms,
        "image_size": [int(rgb_image.shape[1]), int(rgb_image.shape[0])],
        "total_objects": len(detections),
        "category_counts": category_counts,
        "detections": detections,
    }

    return annotated_rgb, payload