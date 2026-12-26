import numpy as np
CLIP_KAPPA = 2.5

def _std(x, axis=None):
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + 1e-12)


def _std_clip_std(x, axis=None, kappa=CLIP_KAPPA):
    return _std(np.clip(_std(x, axis), -kappa, kappa), axis)
