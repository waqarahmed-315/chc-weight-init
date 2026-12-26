import torch
import torch.nn as nn
class InformerRevIN(nn.Module):
    """Reversible instance normalization for multivariate forecasting.

    Statistics are computed independently for every sample and input channel
    across the encoder time dimension. The forecast is denormalized with the
    target channel statistics, so losses and reported metrics remain on the
    dataset-standardized target scale used by the original Informer pipeline.
    """

    def __init__(self, num_features, affine=True, eps=1e-5):
        super().__init__()
        self.num_features = int(num_features)
        self.affine = bool(affine)
        self.eps = float(eps)

        if self.affine:
            self.affine_weight = nn.Parameter(
                torch.ones(1, 1, self.num_features)
            )
            self.affine_bias = nn.Parameter(
                torch.zeros(1, 1, self.num_features)
            )

        self._mean = None
        self._stdev = None

    def normalize(self, x):
        self._mean = x.mean(dim=1, keepdim=True).detach()
        variance = x.var(dim=1, keepdim=True, unbiased=False)
        self._stdev = torch.sqrt(variance + self.eps).detach()

        x = (x - self._mean) / self._stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def normalize_decoder_target(self, x_dec, label_len, target_index=-1):
        """Normalize known decoder targets; preserve future zero placeholders.

        In the MS notebooks, the known univariate target is repeated over the
        decoder input channels. Therefore, all known decoder channels use the
        encoder target channel's RevIN statistics and affine parameters.
        """
        if self._mean is None or self._stdev is None:
            raise RuntimeError('RevIN.normalize must run before decoder normalization.')

        index = target_index if target_index >= 0 else self.num_features + target_index
        target_mean = self._mean[..., index:index + 1]
        target_stdev = self._stdev[..., index:index + 1]

        known = x_dec[:, :label_len, :]
        known = (known - target_mean) / target_stdev

        if self.affine:
            target_weight = self.affine_weight[..., index:index + 1]
            target_bias = self.affine_bias[..., index:index + 1]
            known = known * target_weight + target_bias

        future = torch.zeros_like(x_dec[:, label_len:, :])
        return torch.cat([known, future], dim=1)

    def denormalize_target(self, forecast, target_index=-1):
        if self._mean is None or self._stdev is None:
            raise RuntimeError('RevIN statistics are unavailable for denormalization.')

        index = target_index if target_index >= 0 else self.num_features + target_index
        target_mean = self._mean[..., index:index + 1]
        target_stdev = self._stdev[..., index:index + 1]

        if self.affine:
            target_weight = self.affine_weight[..., index:index + 1]
            target_bias = self.affine_bias[..., index:index + 1]
            safe_weight = torch.where(
                target_weight.abs() < self.eps,
                torch.full_like(target_weight, self.eps),
                target_weight,
            )
            forecast = (forecast - target_bias) / safe_weight

        return forecast * target_stdev + target_mean

class RevIN(nn.Module):
    """Reversible instance normalization (Kim et al., ICLR 2022).
    Each input window is normalized per variable by its own mean and SD, with a learnable per-variable
    affine map; the forecast of the target variable is mapped back with the same window statistics.
    Its affine parameters start at 1 and 0 in every initialization method (excluded from all arms)."""

    def __init__(self, num_features=7, target_idx=-1, eps=1e-5):
        super().__init__()
        self.eps, self.target_idx = eps, target_idx
        self.affine_weight = nn.Parameter(torch.ones(num_features))
        self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def normalize(self, x, *others):
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        f = lambda t: (t - self.mean) / self.std * self.affine_weight + self.affine_bias
        return (f(x),) + tuple(f(o) for o in others)

    def denormalize(self, out):
        t = self.target_idx
        w, b = self.affine_weight[t], self.affine_bias[t]
        out = (out - b) / (w + self.eps ** 2)
        return out * self.std[:, :, t:t + 1 if t != -1 else None] + self.mean[:, :, t:t + 1 if t != -1 else None]
