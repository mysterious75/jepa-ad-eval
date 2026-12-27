"""Compare ONNX runtime outputs against the PyTorch export wrapper."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.serving.export_onnx import ExportWrapper, load_checkpoint_model


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX parity check")
    parser.add_argument("--checkpoint", default="data/checkpoints/polar-best.pt")
    parser.add_argument("--onnx", nargs="+", default=["data/exports/model.onnx", "data/exports/model_int8.onnx"])
    args = parser.parse_args()

    model, ckpt = load_checkpoint_model(args.checkpoint)
    wrapper = ExportWrapper(model).eval()
    n_features = len(ckpt["feature_names"])
    context = torch.randn(2, int(ckpt["context_len"]), n_features)
    target = torch.randn(2, int(ckpt["future_len"]), n_features)
    conditions = torch.zeros(2, 3)
    with torch.no_grad():
        z_pred, z_target = wrapper(context, target, conditions)
    feeds = {
        "context": context.numpy(),
        "target": target.numpy(),
        "conditions": conditions.numpy(),
    }
    for path in args.onnx:
        session = ort.InferenceSession(path)
        out = session.run(None, feeds)
        print({
            "onnx": path,
            "z_pred_max_abs_diff": float(np.abs(out[0] - z_pred.numpy()).max()),
            "z_target_max_abs_diff": float(np.abs(out[1] - z_target.numpy()).max()),
        })


if __name__ == "__main__":
    main()
