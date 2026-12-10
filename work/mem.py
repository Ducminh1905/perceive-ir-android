import resource, numpy as np, onnxruntime as ort, pathlib
p = pathlib.Path(__file__).parent / "onnx/perceive_ir_256.onnx"
s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
s.run(None, {"input": np.random.rand(1,3,256,256).astype(np.float32)})
print("RAM đỉnh: %.1f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9))
