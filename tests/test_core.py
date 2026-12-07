from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import pytest
import main

ROOT = Path(__file__).resolve().parents[1]

def test_model_loads():
    model = cv2.CascadeClassifier(str(ROOT / "haarcascade_frontalface_default.xml"))
    assert not model.empty()
    assert len(model.detectMultiScale(np.zeros((120, 120), dtype=np.uint8))) == 0

@pytest.mark.parametrize("args", [["--scale", "0"], ["--neighbors", "0"], ["--min-size", "1"], ["--camera", "-1"]])
def test_invalid_config(args):
    with patch("sys.argv", ["main.py", *args]), pytest.raises(SystemExit) as exc:
        main.parse_args()
    assert exc.value.code == 2

def test_defaults():
    with patch("sys.argv", ["main.py"]):
        args = main.parse_args()
    assert args.scale == 0.75
    assert args.camera == 0

def test_unavailable_camera():
    with patch("sys.argv", ["main.py"]), patch("main.cv2.VideoCapture") as capture, patch("main.cv2.destroyAllWindows"):
        camera = capture.return_value
        camera.isOpened.return_value = False
        assert main.main() == 1
        camera.release.assert_called_once()
