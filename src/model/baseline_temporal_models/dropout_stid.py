from basicts.models.STID import STID, STIDConfig
from basicts.modules import ResMLPLayer
import torch.nn as nn

class STIDWithDropout(STID):
    def __init__(self, config: STIDConfig):
        super().__init__(config)
        self.encoder = nn.Sequential(
            *[ResMLPLayer(self.hidden_size, self.intermediate_size, config.hidden_act, dropout=0.15) for _ in range(config.num_layers)])

