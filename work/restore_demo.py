"""Chạy thử Perceive-IR trên máy tính (CPU).

Cách dùng:
  python work/restore_demo.py denoise            # tự thêm nhiễu vào ảnh sạch trong work/clean/
  python work/restore_demo.py restore <ảnh...>   # khôi phục ảnh đã hỏng sẵn
Kết quả lưu trong work/results/.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORK = Path(__file__).resolve().parent
SRC = WORK.parent / "Perceive-IR" / "src"
sys.path.insert(0, str(SRC))

from perceiveIR.evaluate_stage2 import metrics
from perceiveIR.evaluate_stage2_adair import as_tensor, restore_direct
from perceiveIR.model import DinoSemanticEncoder, PerceiveIR


def load_models():
    # weights_only=True: không cho file tải về chạy mã tùy ý khi nạp
    state = torch.load(SRC / "weight/AIO-5D.pth", map_location="cpu", weights_only=True)
    cfg = state["config"]["model"]
    model = PerceiveIR(dim=cfg["dim"], blocks=tuple(cfg["blocks"]), heads=tuple(cfg["heads"]),
                       refinement_blocks=cfg["refinement_blocks"]).eval()
    model.load_state_dict(state["model"], strict=True)
    dino = DinoSemanticEncoder(SRC / "weight/dinov2-base").eval()
    print("Số tham số mạng khôi phục: %.1f triệu" % (sum(p.numel() for p in model.parameters()) / 1e6))
    return model, dino


def save(tensor, path):
    array = (tensor.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def main():
    mode = sys.argv[1]
    paths = [Path(p) for p in sys.argv[2:]] if mode == "restore" else sorted((WORK / "clean").glob("*.png"))
    out = WORK / "results"
    out.mkdir(exist_ok=True)
    model, dino = load_models()
    rng = np.random.RandomState(0)
    for path in paths:
        array = np.asarray(Image.open(path).convert("RGB"))
        clean = None
        if mode == "denoise":
            clean = as_tensor(array)
            array = np.clip(array + rng.randn(*array.shape) * 25, 0, 255).astype(np.uint8)
        low = as_tensor(array)
        start = time.time()
        restored = restore_direct(model, dino, low, torch.device("cpu"))
        line = f"{path.name} {low.shape[2]}x{low.shape[1]}: {time.time() - start:.1f} giây"
        save(low, out / f"{path.stem}_input.png")
        save(restored, out / f"{path.stem}_restored.png")
        if clean is not None:
            before, after = metrics(low, clean), metrics(restored, clean)
            line += (f" | PSNR {before['psnr']:.2f} -> {after['psnr']:.2f}"
                     f" | SSIM {before['ssim']:.3f} -> {after['ssim']:.3f}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
