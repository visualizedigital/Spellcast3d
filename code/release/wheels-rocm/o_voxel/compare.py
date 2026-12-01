import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for k in a.files:
    x, y = a[k], b[k]
    if x.shape != y.shape: print(f"{k:12s} SHAPE {x.shape} vs {y.shape}"); continue
    same = np.array_equal(x, y)
    d = np.abs(x.astype(np.float64) - y.astype(np.float64)).max() if x.size and x.dtype != bool else 0
    print(f"{k:12s} {str(x.shape):18s} identical={same}  maxdiff={d:.3g}")
