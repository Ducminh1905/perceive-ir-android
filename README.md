# Khôi phục ảnh trên Android với Perceive-IR

Đồ án môn lập trình mobile.

## Chuẩn bị
1. `git clone https://github.com/House-yuyu/Perceive-IR.git`
2. Đặt `AIO-5D.pth` vào `Perceive-IR/src/weight/`
3. Đặt `config.json`, `model.safetensors` của [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) vào `Perceive-IR/src/weight/dinov2-base/`
4. Python 3.10: torch 2.4.1, torchvision 0.19.1, transformers 4.57.6, einops, numpy 1.24.4, Pillow, scikit-image, PyYAML, onnx, onnxruntime

## Chạy
- `python work/restore_demo.py denoise`: khử nhiễu thử các ảnh PNG trong `work/clean/`
- `python work/export_onnx.py`: xuất model sang ONNX
