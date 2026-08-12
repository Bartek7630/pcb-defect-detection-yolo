"""
Smoke test for the Gradio app's inference function.

This does NOT load the real YOLO weights (they aren't in the repo, and CI
runners don't have a GPU) - it mocks ultralytics.YOLO so we can verify the
app's own logic (calling predict, plotting results, converting BGR->RGB)
without depending on external model files.
"""
import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))


def test_predict_pcb_converts_bgr_to_rgb():
    fake_plotted = np.zeros((10, 10, 3), dtype=np.uint8)
    fake_plotted[0, 0] = [1, 2, 3]  # distinct BGR pixel to check the flip

    fake_result = MagicMock()
    fake_result.plot.return_value = fake_plotted

    fake_model = MagicMock()
    fake_model.predict.return_value = [fake_result]

    with patch("ultralytics.YOLO", return_value=fake_model):
        app = importlib.import_module("app")
        importlib.reload(app)  # re-run module body against the mocked YOLO

        output = app.predict_pcb(np.zeros((10, 10, 3), dtype=np.uint8))

    fake_model.predict.assert_called_once()
    assert output.shape == (10, 10, 3)
    # BGR [1,2,3] must become RGB [3,2,1] after the [..., ::-1] channel flip
    assert list(output[0, 0]) == [3, 2, 1]
