"""Export a 1D-JEPA serving checkpoint to ONNX, optionally INT8-quantized."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from src.models.jepa_1d import build_model


class ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context, target, conditions):
        condition = self.model.condition_embedding(conditions)
        z_context = self.model.context_encoder(context, condition)
        z_pred = self.model.predictor(z_context, condition)
        z_pred = self.model.pool_predictions(z_pred)
        z_target = self.model.target_encoder(target, condition).mean(dim=1)
        return z_pred, z_target


def load_checkpoint_model(checkpoint: str | Path):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(
        cfg["model"],
        in_features=len(ckpt["feature_names"]),
        ema_momentum=cfg["train"]["ema_momentum"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def export_serving_onnx(
    checkpoint: str | Path,
    out: str | Path,
    quantize: bool = False,
    opset: int = 18,
) -> dict:
    model, ckpt = load_checkpoint_model(checkpoint)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(model).eval()

    n_features = len(ckpt["feature_names"])
    context_len = int(ckpt["context_len"])
    future_len = int(ckpt["future_len"])
    context = torch.randn(1, context_len, n_features)
    target = torch.randn(1, future_len, n_features)
    conditions = torch.zeros(1, 3)

    onnx_path = out if not quantize else out.with_name(out.stem + ".fp32.onnx")
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    export_kwargs = dict(
        input_names=["context", "target", "conditions"],
        output_names=["z_pred", "z_target"],
        dynamic_axes={
            "context": {0: "batch"},
            "target": {0: "batch"},
            "conditions": {0: "batch"},
            "z_pred": {0: "batch"},
            "z_target": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    with torch.no_grad():
        torch.onnx.export(wrapper, (context, target, conditions), onnx_path, **export_kwargs)

    result = {"onnx": str(onnx_path), "quantized": None, "opset": int(opset)}
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(onnx_path), str(out), weight_type=QuantType.QInt8)
        result["quantized"] = str(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 1D-JEPA to ONNX")
    parser.add_argument("--checkpoint", default="data/checkpoints/serving.pt")
    parser.add_argument("--out", default="data/exports/jepa_model.onnx")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    result = export_serving_onnx(args.checkpoint, args.out, args.quantize, args.opset)
    print(result)


if __name__ == "__main__":
    main()
