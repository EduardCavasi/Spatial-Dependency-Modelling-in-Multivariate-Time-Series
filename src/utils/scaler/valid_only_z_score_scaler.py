import torch
import numpy as np
from basicts.scaler import ZScoreScaler
from typing import Union

class ValidOnlyZScoreScaler(ZScoreScaler):
    """
    Replaces only fit(): BasicTS's own version crashes with norm_each_channel=False.
    Mean and std are computed on valid values only. Missing values are 0.
    """
    def fit(self, data: Union[np.ndarray, torch.Tensor]) -> None:
        if self.stats:
            return

        if isinstance(data, np.ndarray):
            data = np.array(data, copy=True)
            data[np.isclose(data, 0.0, atol=5e-5)] = np.nan
            if self.norm_each_channel:
                mean = np.nanmean(data, axis=-2, keepdims=True)
                std = np.nanstd(data, axis=-2, keepdims=True)
                mean = np.nan_to_num(mean, nan=0.0)
                std = np.nan_to_num(std, nan=1.0)
                std[std == 0] = 1.0
            else:
                mean = np.nanmean(data)
                std = np.nanstd(data)
                if np.isnan(mean):
                    mean = 0.0
                if np.isnan(std) or std == 0:
                    std = 1.0
            self.stats['mean'], self.stats['std'] = torch.tensor(mean), torch.tensor(std)
        else:
            valid = ~torch.isclose(data, torch.tensor(0.0, device=data.device, dtype=data.dtype), atol=5e-5)
            data = data.masked_fill(~valid, torch.nan)
            if self.norm_each_channel:
                self.stats['mean'] = torch.nanmean(data, dim=-2, keepdim=True)
                self.stats['std'] = torch.sqrt(torch.nanmean((data - self.stats['mean']) ** 2, dim=-2, keepdim=True))
                self.stats['mean'] = torch.nan_to_num(self.stats['mean'], nan=0.0)
                self.stats['std'] = torch.nan_to_num(self.stats['std'], nan=1.0)
                self.stats['std'][self.stats['std'] == 0] = 1.0
            else:
                self.stats['mean'] = torch.nanmean(data)
                self.stats['std'] = torch.sqrt(torch.nanmean((data - self.stats['mean']) ** 2))
                if torch.isnan(self.stats['mean']):
                    self.stats['mean'] = torch.zeros((), device=data.device, dtype=data.dtype)
                if torch.isnan(self.stats['std']) or self.stats['std'] == 0:
                    self.stats['std'] = torch.ones((), device=data.device, dtype=data.dtype)