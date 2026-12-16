# Offline embedding alignment

Use Python and NumPy. Each `.npy` file must contain a finite numeric matrix. Row `i` in both files must represent the same example. Widths can differ. Use independent examples so duplicates do not cross the split.

```sh
cd workers/kimodo
python alignment.py source.npy target.npy --seed 42 --holdout 0.2 --alpha 1 --out maps
python -m unittest test_alignment
```

Both fits use the same shuffled split and only training rows for centering and fitting. The JSON report gives row counts and held-out errors. RMSE covers all target coordinates. Cosine error is one minus mean row cosine (zero vectors count as zero similarity). Lower is better for both.

- `rotation`: Plato's Key interpreted as orthogonal Procrustes plus one scale. For centered `X.T @ Y = U diag(s) V.T`, use `Q = U @ V.T` and scale by `sum(s) / ||X @ Q||²`. Reflections are allowed. For a narrower target this is a projection followed by a scale fit, not an optimal joint fit.
- `ridge`: minimize `||X W - Y||² + alpha ||W||²` with positive `alpha`. Both methods restore the offset with an unpenalized bias.

Omit `--out` for scores only. Otherwise the command writes the evaluated fits to `rotation.npz` and `ridge.npz`. Load either into PyTorch without a transpose or extra centering:

```python
import numpy as np
import torch

with np.load('maps/rotation.npz') as data:
    out_dim, in_dim = data['weight'].shape
    layer = torch.nn.Linear(in_dim, out_dim)
    layer.load_state_dict({k: torch.from_numpy(data[k]) for k in data})
# Pass float32 source embeddings to layer.
```

Tests use synthetic pairs, not Kimodo outputs. Only the export test needs PyTorch. The utility does not load models or change the worker.
