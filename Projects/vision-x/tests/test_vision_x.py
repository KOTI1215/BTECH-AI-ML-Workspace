import io
import numpy as np
import pytest
from PIL import Image

from modules.detector import (
    load_yolo_model,
    run_detection,
    validate_and_prepare_image,
)
from modules.sorting_simulator import (
    assign_bin,
    process_detections_for_sorting,
)


def _make_dummy_image_bytes(width: int = 320, height: int = 240, color=(40, 120, 200)) -> io.BytesIO:
    """Helper to create an in-memory PNG image buffer for testing."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_empty_input_handling():
    rgb, err = validate_and_prepare_image(None)
    assert rgb is None
    assert err is not None
    assert "No image provided" in err


def test_invalid_file_handling():
    fake_file = io.BytesIO(b"this is definitely not an image")
    rgb, err = validate_and_prepare_image(fake_file)
    assert rgb is None
    assert err is not None
    assert "Invalid image file" in err


def test_valid_image_upload():
    buf = _make_dummy_image_bytes(640, 480)
    rgb, err = validate_and_prepare_image(buf)
    assert err is None
    assert isinstance(rgb, np.ndarray)
    assert rgb.shape == (480, 640, 3)


def test_empty_image_raises_in_detection():
    model = load_yolo_model("yolov8n.pt")
    with pytest.raises(ValueError, match="empty image"):
        run_detection(model, np.array([]))


def test_detection_and_payload_structure():
    model = load_yolo_model("yolov8n.pt")
    rgb_img = np.zeros((480, 640, 3), dtype=np.uint8)
    annotated, payload = run_detection(model, rgb_img, conf_threshold=0.25)

    assert isinstance(annotated, np.ndarray)
    assert annotated.shape == rgb_img.shape
    assert "timestamp" in payload
    assert "latency_ms" in payload
    assert "total_objects" in payload
    assert "category_counts" in payload
    assert "detections" in payload
    assert payload["total_objects"] == len(payload["detections"])
    assert sum(payload["category_counts"].values()) == payload["total_objects"]


def test_sorting_simulation_bin_assignment():
    assert assign_bin("bottle") == "Recyclables"
    assert assign_bin("cell phone") == "Electronics"
    assert assign_bin("apple") == "Food & Organic"
    assert assign_bin("book") == "Office & General"
    assert assign_bin("unknown_alien_part") == "Unassigned"


def test_sorting_simulation_counts():
    sample_detections = [
        {"id": 1, "label": "bottle", "confidence": 0.91, "bbox": [10, 10, 50, 90]},
        {"id": 2, "label": "cup", "confidence": 0.85, "bbox": [60, 10, 100, 80]},
        {"id": 3, "label": "laptop", "confidence": 0.94, "bbox": [120, 40, 260, 180]},
    ]
    result = process_detections_for_sorting(sample_detections)

    assert result["total_sorted"] == 3
    assert result["bin_counts"]["Recyclables"] == 2
    assert result["bin_counts"]["Electronics"] == 1
    assert result["bin_counts"]["Food & Organic"] == 0
    assert len(result["items"]) == 3