"""Compare two affine maps on cached pairs. No encoder or worker required."""
import argparse
import json
from pathlib import Path

import numpy as np


def fit(x, y, alpha):
    mx, my = x.mean(axis=0), y.mean(axis=0)
    x, y = x - mx, y - my
    cross = x.T @ y
    # APPROXIMATION: Does Plato's Key require a proper rotation? Allow reflections.
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    q = u @ vt
    energy = np.sum((x @ q) ** 2)
    rotation = q * (s.sum() / energy if energy else 0)
    ridge = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), cross)
    return {name: {'weight': w.T, 'bias': my - mx @ w}
            for name, w in [('rotation', rotation), ('ridge', ridge)]}


def errors(pred, target):
    norms = np.linalg.norm(pred, axis=1) * np.linalg.norm(target, axis=1)
    cos = np.divide((pred * target).sum(axis=1), norms,
                    out=np.zeros_like(norms), where=norms > 0)
    return {'rmse': float(np.sqrt(np.mean((pred - target) ** 2))),
            'cosine_error': float(1 - cos.clip(-1, 1).mean())}


def evaluate(x, y, *, alpha=1., seed=42, holdout=0.2):
    for a in (x, y):
        if (a.ndim != 2 or not a.shape[1] or a.dtype.kind not in 'fiu'
                or not np.isfinite(a).all()):
            raise ValueError('Expected finite real matrices with at least one column')
    if len(x) != len(y) or len(x) < 3:
        raise ValueError('Need at least three paired rows and equal row counts')
    if not 0 < holdout < 1 or not 0 < alpha < np.inf:
        raise ValueError('Use 0 < holdout < 1 and finite alpha > 0')
    n = max(1, round(len(x) * holdout))
    if len(x) - n < 2:
        raise ValueError('Leave at least two training pairs')
    order = np.random.default_rng(seed).permutation(len(x))
    test, train = order[:n], order[n:]
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    maps = fit(x[train], y[train], alpha)
    scores = {'train': len(train), 'held_out': n}
    for name, params in maps.items():
        scores[name] = errors(x[test] @ params['weight'].T + params['bias'], y[test])
    return scores, maps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('target')
    parser.add_argument('--alpha', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--holdout', type=float, default=0.2)
    parser.add_argument('--out', type=Path, help='Directory for both fitted maps')
    args = parser.parse_args(argv)
    try:
        x = np.load(args.source, allow_pickle=False)
        y = np.load(args.target, allow_pickle=False)
        scores, maps = evaluate(x, y, alpha=args.alpha, seed=args.seed, holdout=args.holdout)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            for name, params in maps.items():
                np.savez(args.out / f'{name}.npz', **params)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
