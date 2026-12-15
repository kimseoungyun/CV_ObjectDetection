"""Optional SSD300 raw-head parity check. Does not change training or decoding."""
import argparse
import json
import torch
from torch import nn
from torch.nn import functional as F
from utils.config import config
from utils.ssd_model import SSD


class ExportNorm(nn.Module):
    """Rescale before squaring small activations in the reduced precision graph."""
    def __init__(self, layer, scale=32.0):
        super().__init__()
        self.weight = layer.weight
        self.scale = scale

    def forward(self, x):
        unit = F.normalize(x * self.scale, dim=1, eps=1e-6)
        return unit * self.weight[None, :, None, None]


class Heads(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        loc, conf, _ = self.model(x)
        return loc, conf


def prepare_export(model):
    """Only call on a disposable SSD300 eval instance, after loading weights."""
    if model.training or not getattr(model.vgg[16], "ceil_mode", False):
        raise ValueError("Expected unmodified eval SSD300")
    # 75x75 after ReLU. Pad the right and bottom boundaries only.
    model.vgg[16] = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.MaxPool2d(2, 2))
    model.L2Norm = ExportNorm(model.L2Norm)
    return Heads(model).eval()


def relative_error(result, ref):
    if result.shape != ref.shape:
        raise ValueError("Unexpected SSD output shape")
    if not torch.isfinite(result).all() or not torch.isfinite(ref).all():
        raise ValueError("Nonfinite SSD output")
    return float((result.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-8))


@torch.no_grad()
def check(weights=None):
    import openvino as ov
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = SSD("train", config()).eval()
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    scales = (1, 0.01, 128, 0)
    samples = [torch.randn(1, 3, 300, 300) * s for s in scales]
    refs = [Heads(model)(x) for x in samples]
    graph = ov.convert_model(prepare_export(model), example_input=samples[0],
                             input=list(samples[0].shape))
    compiled = ov.Core().compile_model(graph, "NPU")
    devices = list(compiled.get_property("EXECUTION_DEVICES"))
    if not devices or any(d.split(".")[0] != "NPU" for d in devices):
        raise RuntimeError(devices)
    rows = []
    for x, targets in zip(samples, refs):
        outputs = compiled([x.numpy()])
        errors = []
        for i, ref in enumerate(targets):
            result = torch.from_numpy(outputs[i].copy())
            errors.append(relative_error(result, ref))
        rows.append(dict(location=errors[0], classification=errors[1]))
    print(json.dumps(dict(devices=devices, checkpoint=bool(weights), input_scales=scales,
                          relative_l2=rows),
                     indent=2, allow_nan=False))
    if max(v for r in rows for v in r.values()) > .01:
        raise SystemExit("Relative error exceeds 1% on synthetic input. Keep CPU.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights")
    check(parser.parse_args().weights)
