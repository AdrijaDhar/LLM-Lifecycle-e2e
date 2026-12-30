"""Bundle the tiny pretraining test as a self-contained Kaggle script."""
import json
import sys
from pathlib import Path

kernel, folder = sys.argv[1:]
out = Path(folder)
out.mkdir(exist_ok=True)
metadata = json.loads(Path("kaggle/kernel-metadata.json").read_text())
metadata.update(id=kernel, title="Forge Training Smoke", code_file="smoke.py",
                is_private="true")
files = [
    "scripts/pretrain.py",
    "src/forge/data/loader.py",
    "src/forge/model/config.py",
    "src/forge/model/transformer.py",
    "src/forge/training/checkpoint.py",
    "src/forge/training/schedule.py",
]
sources = {name: Path(name).read_text() for name in files}
script = Path("kaggle/smoke_template.py").read_text().replace(
    "SOURCES = {}", f"SOURCES = {sources!r}"
)
compile(script, "smoke.py", "exec")
(out / "smoke.py").write_text(script)
(out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
