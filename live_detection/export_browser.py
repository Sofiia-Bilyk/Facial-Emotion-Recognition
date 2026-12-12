"""Export the root checkpoint to ONNX and check matching numerical outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
import onnx
import onnxruntime as ort

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import model_from_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(__file__).resolve().parents[1] / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(checkpoint).eval()
    path = args.output / "emotion.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 48, 48), str(path),
                      input_names=["image"], output_names=["scores"],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_error = 0.0
    for _ in range(20):
        pixels = rng.random((1, 1, 48, 48), dtype=np.float32)
        with torch.inference_mode():
            expected = model(torch.from_numpy(pixels)).numpy()
        actual = session.run(None, {"image": pixels})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        assert actual.argmax() == expected.argmax()
        max_error = max(max_error, float(np.abs(actual - expected).max()))
    manifest = {"classNames": list(checkpoint["class_names"]),
                "epoch": checkpoint["epoch"], "validationMacroF1": checkpoint["macro_f1"],
                "checkpointSha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "onnxSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "validation": {"samples": 20, "maxAbsoluteLogitError": max_error}}
    (args.output / "model.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
