"""Run ten steps on synthetic tokens. Only the checkpoint and log persist."""
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SOURCES = {}


def train():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, source in SOURCES.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
        sys.path.insert(0, str(root / "src"))
        (root / "meta.json").write_text('{"vocab_size":512,"dtype":"uint16"}')
        rng = np.random.default_rng(42)
        for split in ("train", "val"):
            rng.integers(512, size=8192, dtype=np.uint16).tofile(root / f"{split}.bin")
        sys.argv = [
            str(root / "scripts/pretrain.py"), "--preset", "tiny",
            "--tokens-dir", tmp, "--out", "smoke", "--steps", "10",
            "--warmup", "2", "--seq-len", "64", "--batch-size", "2",
            "--log-every", "1", "--eval-every", "10", "--eval-batches", "2",
            "--no-compile",
        ]
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "mlx[cuda12]==0.33.0"], check=True)
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    train()
