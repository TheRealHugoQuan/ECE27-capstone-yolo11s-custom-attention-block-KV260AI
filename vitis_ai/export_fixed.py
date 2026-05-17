"""
Export quantized model — correct Vitis AI method
The vai::fix_neuron ops require Vitis AI native export, not torch.onnx
"""
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from pytorch_nndct.apis import torch_quantizer

MODEL_PATH = "/workspace/project/models/best.pt"
OUTPUT_DIR = "/workspace/project/output"
INPUT_SIZE = (640, 640)
DEVICE     = torch.device('cpu')

from ultralytics import YOLO
yolo  = YOLO(MODEL_PATH)
model = yolo.model.float().eval().to(DEVICE)
dummy = torch.randn(1, 3, *INPUT_SIZE)

print("Creating test-mode quantizer...")
quantizer = torch_quantizer(
    quant_mode = 'test',
    module     = model,
    input_args = (dummy,),
    output_dir = OUTPUT_DIR,
    device     = DEVICE
)

quant_model = quantizer.quant_model
quant_model.eval()

# Run forward pass
print("Running forward pass...")
calib_img = sorted(Path("/workspace/project/calibration").glob("*.jpg"))[0]
img = Image.open(calib_img).convert('RGB').resize(INPUT_SIZE)
arr = np.array(img, dtype=np.float32) / 255.0
arr = np.transpose(arr, (2, 0, 1))
inp = torch.from_numpy(arr).unsqueeze(0)

with torch.no_grad():
    out = quant_model(inp)
print(f"Output: {out[0].shape}")

# Method 1: TorchScript export (permission fixed)
print("\nExporting TorchScript...")
try:
    quantizer.export_torch_script()
    print("TorchScript OK")
except Exception as e:
    print(f"TorchScript failed: {e}")

# Method 2: xmodel export — let it crash but capture the error
print("\nAttempting xmodel export...")
print("(This may crash on C2PSA — that is expected and documented)")
try:
    quantizer.export_xmodel(
        output_dir   = OUTPUT_DIR,
        deploy_check = False
    )
    print("xmodel exported!")
except SystemExit:
    print("xmodel export crashed on C2PSA (expected)")
    print("This is the documented DPU limitation")
except Exception as e:
    print(f"xmodel export error: {type(e).__name__}: {e}")

# List all files
print("\nAll output files:")
for f in sorted(Path(OUTPUT_DIR).rglob("*")):
    if f.is_file() and '__pycache__' not in str(f):
        size = f.stat().st_size / 1024
        print(f"  {str(f.relative_to(OUTPUT_DIR)):<50} {size:>8.1f} KB")
