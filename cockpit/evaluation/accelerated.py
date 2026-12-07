"""用 PyTorch 执行本项目固定的 SimSwap 256 ONNX 网络。"""
import onnx
import torch
from torch.nn import functional as F


class TorchSwap:
    def __init__(self, path, device):
        self.device = device
        graph = onnx.load(path).graph
        weights = {t.name: torch.tensor(onnx.numpy_helper.to_array(t), device=device)
                   for t in graph.initializer}
        self.conv = []
        self.style = []
        for node in graph.node:
            if node.op_type in ("Conv", "Gemm"):
                params = tuple(weights[key] for key in node.input[1:])
                if node.op_type == "Conv":
                    self.conv.append(params)
                else:
                    self.style.append(params)
        if len(self.conv) != 26 or len(self.style) != 18:
            raise ValueError("需要 SimSwap 256 权重")

    @torch.inference_mode()
    def run(self, outputs, inputs):
        source = torch.as_tensor(inputs["source"], device=self.device)
        x = torch.as_tensor(inputs["target"], device=self.device)
        x = F.conv2d(F.pad(x, (3,) * 4, mode="reflect"), *self.conv[0]).relu()
        for params in self.conv[1:4]:
            x = F.conv2d(x, *params, stride=2, padding=1).relu()
        for i, params in enumerate(self.style):
            if i % 2 == 0:
                residual = x
            x = F.conv2d(F.pad(x, (1,) * 4, mode="reflect"), *self.conv[4+i])
            x = F.instance_norm(x, eps=1e-8)
            scale, shift = F.linear(source, *params).view(1, 2, -1, 1, 1).unbind(1)
            x = x * (1 + scale) + shift
            x = x.relu() if i % 2 == 0 else x + residual
        for params in self.conv[22:25]:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = F.conv2d(x, *params, padding=1).relu()
        x = F.conv2d(F.pad(x, (3,) * 4, mode="reflect"), *self.conv[-1])
        return [((x.tanh() + 1) / 2).cpu().numpy()]
