"""Gộp DINOv2 + mạng khôi phục thành một file ONNX (ô ảnh 256x256) và kiểm tra kết quả."""

import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import Dinov2Model

from restore_demo import SRC, WORK, load_models

SIZE = 256


class Combined(torch.nn.Module):
    def __init__(self, model, dino):
        super().__init__()
        self.model, self.dino = model, dino

    def forward(self, image):
        return self.model(image, self.dino(image))[0].clamp(0, 1)


model, dino = load_models()
# attention "eager" xuất được sang ONNX (bản sdpa mặc định thì không)
dino.encoder = Dinov2Model.from_pretrained(str(SRC / "weight/dinov2-base"), local_files_only=True,
                                           attn_implementation="eager").eval()
net = Combined(model, dino).eval()
example = torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
path = WORK / "onnx" / "perceive_ir_256.onnx"
path.parent.mkdir(exist_ok=True)

with torch.no_grad():
    start = time.time()
    expected = net(example).numpy()
    print(f"PyTorch 1 ô: {time.time() - start:.1f} giây")
    torch.onnx.export(net, example, str(path), opset_version=17,
                      input_names=["input"], output_names=["output"])

session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
start = time.time()
actual = session.run(None, {"input": example.numpy()})[0]
print(f"ONNX 1 ô: {time.time() - start:.1f} giây")
print(f"Sai lệch lớn nhất: {np.abs(actual - expected).max():.5f} (ảnh trong khoảng 0..1)")
print(f"Dung lượng: {sum(f.stat().st_size for f in path.parent.iterdir()) / 1e6:.0f} MB")
