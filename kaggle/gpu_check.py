"""Check the Kaggle runtime before moving Forge training data."""
import platform
import subprocess
import sys

print(sys.version, platform.libc_ver(), flush=True)
subprocess.run(["nvidia-smi"], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "mlx[cuda12]>=0.32.2"], check=True
)

import mlx.core as mx

mx.set_default_device(mx.gpu)
x = mx.random.normal((1024, 1024))
y = x @ x.T
mx.eval(y)
assert mx.all(mx.isfinite(y)).item()
print("MLX matrix multiplication passed on", mx.default_device())
if sys.version_info < (3, 12):
    print("Forge requires Python 3.12 or newer.")
