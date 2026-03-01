# SpineVoxel
SpineVoxel is a tool for medical image segmentation of the intervertebral disc, providing both a CLI and a Python API for high-level inference using ONNX


 
## Quick Start
To get the project running locally, follow these steps:


```bash

# Clone the repository
git clone https://github.com/MattiaPerrone123/SpineVoxel.git
cd SpineVoxel

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Upgrade packaging tools
python -m pip install -U pip setuptools wheel

# Install the package
python -m pip install .

# Verify installation
spinevoxel --help

```



## Installation

 
### Development Install

  

To install with development and testing dependencies:

  

```bash

python  -m  pip  install  -e  ".[dev]"

```

  

### Training Dependencies

  

Training features (PyTorch + MONAI) are optional. To include them, use:

  

```bash

python  -m  pip  install  -e  ".[train]"

```

  

>  **Note:** For PyTorch installation specifics (CUDA vs. CPU), please refer to the [official PyTorch website](https://pytorch.org/).

  
  

## Usage

  

### Command Line Interface (CLI)

 
Run segmentation on a single volume directly from your terminal:

  

```bash

spinevoxel  predict  \
--in /path/to/input_volume.mha \
--out  /path/to/output_mask.mha  \
--weights /path/to/model.onnx

```

  

**Arguments:**

  

| Flag | Description |
|------|-------------|
| `--in` | Path to the input image volume |
| `--out` | Path for the generated output mask file |
| `--weights` | Path to the ONNX model file |

  

**Technical Details:**

-  **Spatial Space:** The output mask is written in the same spatial space as the input image (shape, spacing, and orientation are preserved).
-  **Formats:** Supports formats compatible with SimpleITK (e.g., `.mha`, `.nii`, `.nii.gz`).

  

### Python API

 
You can also integrate the inference pipeline into your own Python scripts:

  

```python

from pathlib import Path
from spinevoxel.inference import load_session
from spinevoxel.predict import predict_volume

#Initialize the ONNX session
session=load_session("best.onnx")

#Run prediction
predict_volume(
in_path=Path("input.mha"),
out_path=Path("mask.mha"),
session=session
)

```



## License
This project is licensed under the MIT License.