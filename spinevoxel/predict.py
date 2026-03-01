from pathlib import Path
from spinevoxel.inference import load_session, predict
from spinevoxel.utils import set_seed


def predict_volume(
    in_path: Path,
    out_path: Path,
    session=None,
    onnx_path: Path | None = None,
    seed: int = 0,
):
    in_path = Path(in_path)
    out_path = Path(out_path)

    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    if session is None:
        if onnx_path is None:
            raise ValueError("Provide either session or onnx_path.")
        session = load_session(onnx_path)

    mask = predict(session, in_path, save_path=out_path)

    return mask