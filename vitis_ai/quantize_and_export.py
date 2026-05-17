"""
YOLO11s Complete Quantization Pipeline
=======================================
Step 1: Calibration pass (compute INT8 scale factors)
Step 2: Export quantized ONNX (avoids XIR crash on C2PSA)
Step 3: Compile with vai_c_xir for KV260 DPU

Vitis AI 3.5.0 | Target: KV260 DPUCZDX8G
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from pytorch_nndct.apis import torch_quantizer

MODEL_PATH = "/workspace/project/models/best.pt"
CALIB_DIR  = "/workspace/project/calibration"
OUTPUT_DIR = "/workspace/project/output"
INPUT_SIZE = (640, 640)
NUM_CALIB  = 200
DEVICE     = torch.device('cpu')
ARCH_JSON  = "/opt/vitis_ai/conda/envs/vitis-ai-wego-torch/lib/python3.8/site-packages/vaic/arch/DPUCZDX8G/KV260/arch.json"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def preprocess(path):
    img = Image.open(path).convert('RGB').resize(INPUT_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)

# ================================================================
# STEP 1: CALIBRATION
# ================================================================
print("=" * 60)
print("STEP 1: CALIBRATION (FP32 → INT8 scale factors)")
print("=" * 60)

from ultralytics import YOLO
yolo  = YOLO(MODEL_PATH)
model = yolo.model.float().eval().to(DEVICE)
dummy = torch.randn(1, 3, *INPUT_SIZE)

print(f"  Model: {sum(p.numel() for p in model.parameters()):,} params")

quantizer_calib = torch_quantizer(
    quant_mode = 'calib',
    module     = model,
    input_args = (dummy,),
    output_dir = OUTPUT_DIR,
    device     = DEVICE
)

quant_model = quantizer_calib.quant_model
quant_model.eval()

calib_imgs = sorted(Path(CALIB_DIR).glob("*.jpg"))[:NUM_CALIB]
print(f"  Calibrating with {len(calib_imgs)} images...")

with torch.no_grad():
    for i, img_path in enumerate(calib_imgs):
        try:
            quant_model(preprocess(img_path))
        except Exception as e:
            pass
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(calib_imgs)} done")

quantizer_calib.export_quant_config()
print("  Calibration complete. quant_info.json saved.")

# ================================================================
# STEP 2: EXPORT QUANTIZED ONNX
# ================================================================
print("\n" + "=" * 60)
print("STEP 2: EXPORT QUANTIZED MODEL")
print("=" * 60)

# Create test-mode quantizer (loads calibration data)
quantizer_test = torch_quantizer(
    quant_mode = 'test',
    module     = model,
    input_args = (dummy,),
    output_dir = OUTPUT_DIR,
    device     = DEVICE
)

quant_model_test = quantizer_test.quant_model
quant_model_test.eval()

# Must run forward pass before any export
print("  Running required forward pass...")
with torch.no_grad():
    sample = preprocess(calib_imgs[0])
    out = quant_model_test(sample)
print(f"  Output shape: {out[0].shape}")

# Export quantized ONNX (bypasses XIR C2PSA crash)
print("  Exporting quantized ONNX...")
try:
    with torch.no_grad():
        torch.onnx.export(
            quant_model_test,
            sample,
            f"{OUTPUT_DIR}/best_quantized.onnx",
            opset_version=13,
            input_names=['images'],
            output_names=['output'],
            dynamic_axes=None
        )
    onnx_size = os.path.getsize(f"{OUTPUT_DIR}/best_quantized.onnx") / (1024*1024)
    print(f"  Quantized ONNX saved: {onnx_size:.1f} MB")
except Exception as e:
    print(f"  ONNX export error: {e}")

# Also try TorchScript export
print("  Exporting TorchScript...")
try:
    quantizer_test.export_torch_script()
    print("  TorchScript saved.")
except Exception as e:
    print(f"  TorchScript error: {e}")

# ================================================================
# STEP 3: COMPILE FOR KV260 DPU
# ================================================================
print("\n" + "=" * 60)
print("STEP 3: COMPILE FOR KV260 DPU")
print("=" * 60)

onnx_path = f"{OUTPUT_DIR}/best_quantized.onnx"
compiled_dir = f"{OUTPUT_DIR}/compiled"
os.makedirs(compiled_dir, exist_ok=True)

if os.path.exists(onnx_path):
    print(f"  Compiling {onnx_path} for KV260...")
    ret = os.system(f"""vai_c_xir \
      -x {onnx_path} \
      -a {ARCH_JSON} \
      -o {compiled_dir} \
      -n yolo11s_bdd \
      2>&1 | tee {OUTPUT_DIR}/compile_log.txt""")
    print(f"  Compiler exit code: {ret}")
else:
    print("  No quantized ONNX found. Skipping compilation.")

# ================================================================
# SUMMARY
# ================================================================
print("\n" + "=" * 60)
print("PIPELINE COMPLETE — OUTPUT FILES")
print("=" * 60)

for f in sorted(Path(OUTPUT_DIR).rglob("*")):
    if f.is_file() and '__pycache__' not in str(f):
        size = f.stat().st_size / 1024
        print(f"  {str(f.relative_to(OUTPUT_DIR)):<50} {size:>8.1f} KB")
