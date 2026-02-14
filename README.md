# SpineVision — quick setup (pip/venv)

This repository contains a Jupyter notebook for preprocessing, training and QA of a 3D UNet segmentation pipeline.

Recommended Python workflow (macOS, zsh): use a virtualenv + pip and keep heavy model files out of regular git.

1) Create and activate a virtual environment

```bash
# from repo root
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
```

2) Install dependencies

We keep `torch` separate because the correct wheel depends on your CUDA/CPU setup. See https://pytorch.org for the precise command.

Example (CPU-only):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

3) Notebook

- Open `segmentation_deployment_v3.ipynb` with Jupyter or VS Code.
- Edit the `curr_dir` variables in the notebook cells to point to your local data path (the notebook was originally authored for Colab paths).

4) Model weights and large files

- Do NOT commit large binaries to normal git. Options:
  - Use Git LFS: `git lfs install` and `git lfs track "*.pt"` (we included a `.gitattributes` file to help track common extensions). You still need to run `git lfs install` locally before pushing.
  - Store weights externally (Google Drive, S3) and provide a small download script (recommended for public repos).

By default the repo contains a `ckpt_unet3d/` folder (use it locally). If you push checkpoints, prefer Git LFS or host them outside the repo and add a small `scripts/download_weights.sh` to fetch them.

5) Useful files added

- `requirements.txt` — curated runtime deps (note: `torch` not pinned).
- `.gitignore` — ignores virtualenv, Jupyter checkpoints and model files.
- `.gitattributes` — optional Git LFS tracking for common model extensions.

6) Quick commands summary

```bash
# create venv
python3 -m venv .venv
source .venv/bin/activate

# install torch (pick correct command from pytorch.org)
pip install torch ...

# install other deps
pip install -r requirements.txt

# start jupyter lab (if you have it)
jupyter lab
```

If you want, I can:
- add a small helper script `scripts/setup_env.sh` that runs the commands above,
- add a `weights/README.md` with instructions for downloading the existing `ckpt_unet3d/best.weights.pt`, or
- initialize Git LFS for this repo (I can create a small `scripts/init_lfs.sh` which runs the `git lfs` commands — you still must run them locally).
