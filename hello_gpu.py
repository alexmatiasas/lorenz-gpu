import cupy as cp
import numpy as np

print("CuPy", cp.__version__)
print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode())

x = cp.arange(1_000_000, dtype=cp.float64)
gpu_sum = float((x * 2).sum())
cp.cuda.Stream.null.synchronize()

cpu_sum = float((np.arange(1_000_000, dtype=np.float64) * 2).sum())
print("GPU:", gpu_sum, "| CPU:", cpu_sum, "| iguales:", gpu_sum == cpu_sum)
