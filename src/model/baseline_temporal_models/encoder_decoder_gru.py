import math
import torch
from torch import nn
from typing import Optional

from dataclasses import dataclass

from basicts.configs import BasicTSModelConfig

from src.model.basic_model.static import StaticModel

@dataclass
class EncoderDecoderGRUConfig(BasicTSModelConfig):
    input_size: int = 1 # this is the nr of features per input example at one timestamp
    input_len: int = 12 # this is only for compatibility with the runner (not used)
    use_stid_like_embeddings: bool = False
    use_spatial: bool = False
    output_len: int = 12
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    use_tod: bool = False
    use_dow: bool = False
    teacher_forcing: bool = False
    scheduled_sampling: bool = False
    sampling_schedule: str = "linear"
    end_scheduled_sampling: int = 40

def stid_features(B: int, S: int, L: int, timestamps: Optional[torch.Tensor], spatial_emb, time_in_day_emb, day_in_week_emb) -> list:
    # each returned tensor is (B * S, L, emb_size); ordering is b * S + s
    features = []
    if spatial_emb is not None:
        features.append(spatial_emb.unsqueeze(0).expand(B, -1, -1).reshape(B * S, 1, -1).expand(-1, L, -1))
    if time_in_day_emb is not None:
        idx = (timestamps[:, :, 0] * time_in_day_emb.shape[0]).long()
        features.append(time_in_day_emb[idx].repeat_interleave(S, dim=0))
    if day_in_week_emb is not None:
        idx = (timestamps[:, :, 1] * day_in_week_emb.shape[0]).long()
        features.append(day_in_week_emb[idx].repeat_interleave(S, dim=0))
    return features

class Encoder(nn.Module):
    def __init__(self, config: EncoderDecoderGRUConfig, spatial_emb: nn.Parameter = None, time_in_day_emb: nn.Parameter = None, day_in_week_emb: nn.Parameter = None):
        super().__init__()
        assert config.input_size == 1 or config.input_size == 207, "either single sensor per example or all per example"
        assert not (config.input_size == 207 and config.use_stid_like_embeddings), "stid like embeddings only available for single sensor model"

        self.use_stid_like_embeddings = config.use_stid_like_embeddings
        self.use_spatial = config.use_spatial
        self.use_dow = config.use_dow
        self.use_tod = config.use_tod
        self.num_time_in_day = 288
        self.num_day_in_week = 7
        self.tid_hidden_size = 32
        self.diw_hidden_size = 32
        self.spatial_hidden_size = 32
        if self.use_stid_like_embeddings:
            self.nr_features = config.input_size + (self.spatial_hidden_size if self.use_spatial else 0) + (self.diw_hidden_size if self.use_dow else 0) + (self.tid_hidden_size if self.use_tod else 0)
        else:
            self.nr_features = config.input_size + (2 if self.use_tod else 0) + (2 if self.use_dow else 0)
        self.input_size = config.input_size  

        self.spatial_emb = spatial_emb
        self.time_in_day_emb = time_in_day_emb
        self.day_in_week_emb = day_in_week_emb

        self.gru = nn.GRU(
            input_size=self.nr_features,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=True
        )

    def forward(self, inputs: torch.Tensor, inputs_timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_tod or self.use_dow:
            assert inputs_timestamps is not None
        B, L, S = inputs.shape
        if self.input_size == 1:
            # inputs = (batch_size, input_len, S) -> we want (batch_size * S, input_len, 1)
            x = inputs.permute(0, 2, 1).reshape(B * S, L, 1)


            features = [x]
            if self.use_stid_like_embeddings:
                features += stid_features(B, S, L, inputs_timestamps, self.spatial_emb, self.time_in_day_emb, self.day_in_week_emb)
            else:
                t = inputs_timestamps.permute(0, 2, 1) if inputs_timestamps is not None else None # t = (batch_size, 2, input_len)
                if self.use_tod:
                    features.append(torch.sin(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, L, 1))
                    features.append(torch.cos(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, L, 1))
                if self.use_dow:
                    features.append(torch.sin(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, L, 1))
                    features.append(torch.cos(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, L, 1))
        else:
            x = inputs
            features = [x]
            t = inputs_timestamps # t = (batch_size, input_len, 2)
            if self.use_tod:
                features.append(torch.sin(2 * torch.pi * t[:, :, 0:1]))
                features.append(torch.cos(2 * torch.pi * t[:, :, 0:1]))
            if self.use_dow:
                features.append(torch.sin(2 * torch.pi * t[:, :, 1:2]))
                features.append(torch.cos(2 * torch.pi * t[:, :, 1:2]))

        x = torch.cat(features, dim=-1)

        _, h = self.gru(x)
        # h will be the last activations and will have shape (nr_layers, batch_size, hidden_size)
        return h

class EncoderDecoderGRU(nn.Module):
    def __init__(self, config: EncoderDecoderGRUConfig):
        super().__init__()
        assert config.input_size == 1 or config.input_size == 207, "either single sensor per example or all per example"
        assert not (config.input_size == 207 and config.use_stid_like_embeddings), "stid like embeddings only available for single sensor model"

        self.last_valid_model = StaticModel()

        self.use_stid_like_embeddings = config.use_stid_like_embeddings
        self.use_spatial = config.use_spatial
        self.use_dow = config.use_dow
        self.use_tod = config.use_tod
        self.num_time_in_day = 288
        self.num_day_in_week = 7
        self.tid_hidden_size = 32
        self.diw_hidden_size = 32
        self.spatial_hidden_size = 32
        if self.use_stid_like_embeddings:
            self.nr_features = config.input_size + (self.spatial_hidden_size if self.use_spatial else 0) + (self.diw_hidden_size if self.use_dow else 0) + (self.tid_hidden_size if self.use_tod else 0)
        else:
            self.nr_features = config.input_size + (2 if self.use_tod else 0) + (2 if self.use_dow else 0)

        self.spatial_emb = None
        self.time_in_day_emb = None
        self.day_in_week_emb = None
        if self.use_stid_like_embeddings:
            if self.use_spatial:
                self.spatial_emb = nn.Parameter(
                            torch.empty(207, self.spatial_hidden_size))
                nn.init.xavier_uniform_(self.spatial_emb)
            if self.use_tod:
                self.time_in_day_emb = nn.Parameter(
                            torch.empty(self.num_time_in_day, self.tid_hidden_size))
                nn.init.xavier_uniform_(self.time_in_day_emb)
            if self.use_dow:
                self.day_in_week_emb = nn.Parameter(
                            torch.empty(self.num_day_in_week, self.diw_hidden_size))
                nn.init.xavier_uniform_(self.day_in_week_emb)

        self.input_size = config.input_size

        self.output_len = config.output_len
        self.teacher_forcing = config.teacher_forcing
        self.scheduled_sampling = config.scheduled_sampling
        assert config.sampling_schedule in ("linear", "cosine", "inverse-sigmoid", "exponential")
        self.sampling_schedule = config.sampling_schedule
        self.end_scheduled_sampling = config.end_scheduled_sampling

        self.encoder = Encoder(config, self.spatial_emb, self.time_in_day_emb, self.day_in_week_emb)

        self.decoder = nn.GRU(
            input_size=self.nr_features,
            hidden_size=config.hidden_size, 
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=True
        )

        self.gate = nn.Parameter(torch.ones(self.output_len))
        self.fc = nn.Linear(config.hidden_size + config.input_size, config.input_size)

    def _forward_teacher_forcing(self, inputs: torch.Tensor, inputs_timestamps: Optional[torch.Tensor] = None, targets: Optional[torch.Tensor] = None, targets_timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        assert targets is not None, "Must provide [targets] for teacher_forcing"
        B, _, S = inputs.shape
        activations = self.encoder(inputs, inputs_timestamps)

        if self.input_size == 1:
            last_speed_input = self.last_valid_model(inputs, 1).permute(0, 2, 1).reshape(B * S, 1, 1)
            targets = targets.permute(0, 2, 1).reshape(B * S, self.output_len, 1)
            targets = torch.cat([last_speed_input, targets[:, :-1, :]], dim=1)
            features = [targets]
            if self.use_stid_like_embeddings:
                features += stid_features(B, S, self.output_len, targets_timestamps, self.spatial_emb, self.time_in_day_emb, self.day_in_week_emb)
            else:
                t = targets_timestamps.permute(0, 2, 1) if targets_timestamps is not None else None
                if self.use_tod:
                    tod_sin = torch.sin(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    tod_cos = torch.cos(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    features.append(tod_sin)
                    features.append(tod_cos)
                if self.use_dow:
                    dow_sin = torch.sin(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    dow_cos = torch.cos(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    features.append(dow_sin)
                    features.append(dow_cos)
        else:
            last_speed_input = self.last_valid_model(inputs, 1).reshape(B, 1, S)
            targets = torch.cat([last_speed_input, targets[:, :-1, :]], dim=-2)
            features = [targets]
            t = targets_timestamps
            if self.use_tod:
                features.append(torch.sin(2 * torch.pi * t[:, :, 0:1]))
                features.append(torch.cos(2 * torch.pi * t[:, :, 0:1]))
            if self.use_dow:
                features.append(torch.sin(2 * torch.pi * t[:, :, 1:2]))
                features.append(torch.cos(2 * torch.pi * t[:, :, 1:2]))
        
        decoder_input = torch.cat(features, dim=-1)
        out, _ = self.decoder(decoder_input, activations)

        g = self.gate.view(1, -1, 1)
        y = self.fc(torch.cat([out, g * last_speed_input.expand(-1, self.output_len, -1)], dim=-1))
        if self.input_size == 1:
            return y.reshape(B, S, -1).permute(0, 2, 1) # y = (batch_size, output_len, 207)
        else:
            return y
    
    def _forward_autoregressive(self, inputs: torch.Tensor, inputs_timestamps: Optional[torch.Tensor] = None, targets_timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, _, S = inputs.shape
        activations = self.encoder(inputs, inputs_timestamps)

        predictions = []
        stid = []

        if self.input_size == 1:
            # calculate output timestamps
            if self.use_stid_like_embeddings:
                stid = stid_features(B, S, self.output_len, targets_timestamps, self.spatial_emb, self.time_in_day_emb, self.day_in_week_emb)
            else:
                t = targets_timestamps.permute(0, 2, 1) if targets_timestamps is not None else None
                if self.use_tod:
                    tod_sin = torch.sin(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    tod_cos = torch.cos(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                if self.use_dow:
                    dow_sin = torch.sin(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    dow_cos = torch.cos(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
            
            speed_input = self.last_valid_model(inputs, 1).permute(0, 2, 1).reshape(B * S, 1, 1)
         
        else:
            t = targets_timestamps
            if self.use_tod:
                tod_sin = torch.sin(2 * torch.pi * t[:, :, 0:1])
                tod_cos = torch.cos(2 * torch.pi * t[:, :, 0:1])

            if self.use_dow:
                dow_sin = torch.sin(2 * torch.pi * t[:, :, 1:2])
                dow_cos = torch.cos(2 * torch.pi * t[:, :, 1:2])

            speed_input = self.last_valid_model(inputs, 1).reshape(B, 1, S)
        
        base = speed_input

        for i in range(self.output_len):
            features = [speed_input]
            if self.use_stid_like_embeddings:
                features += [e[:, i:i+1, :] for e in stid]
            else:
                if self.use_tod:
                    features.append(tod_sin[:, i:i+1, :])
                    features.append(tod_cos[:, i:i+1, :])

                if self.use_dow:
                    features.append(dow_sin[:, i:i+1, :])
                    features.append(dow_cos[:, i:i+1, :])

            decoder_input = torch.cat(features, dim=-1) # one -> (B * S, 1, nr_features) / all -> (B, 1, nr_features)
        
            out, h = self.decoder(decoder_input, activations)
            prediction = self.fc(torch.cat([out, self.gate[i] * base], dim=-1))
            predictions.append(prediction)

            speed_input = prediction
            activations = h

        predictions = torch.cat(predictions, dim=-2)
        if self.input_size == 1:
            return predictions.reshape(B, S, self.output_len).permute(0, 2, 1)
        else:
            return predictions

    def __teacher_forcing_ratio(self, epoch: int) -> float:
        start, end = 10, self.end_scheduled_sampling
        if epoch <= start:
            return 1.0
        if epoch >= end:
            return 0.0
        t = (epoch - start) / (end - start)
        if self.sampling_schedule == "linear":
            return 1.0 - t
        if self.sampling_schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * t))
        if self.sampling_schedule == "inverse-sigmoid":
            return 1.0 / (1.0 + math.exp((t - 0.5) * 7.5))
        return 0.9 ** (t * 30)
        
    def _forward_scheduled_sampling(self, inputs: torch.Tensor, inputs_timestamps: Optional[torch.Tensor] = None, targets: Optional[torch.Tensor] = None, targets_timestamps: Optional[torch.Tensor] = None, epoch: Optional[int] = None) -> torch.Tensor:
        assert targets is not None, "Must provide [targets] for scheduled_sampling"
        assert epoch is not None, "Must provide [epoch] for scheduled_sampling"
        B, _, S = inputs.shape
        activations = self.encoder(inputs, inputs_timestamps)

        predictions = []
        stid = []

        if self.input_size == 1:
            # calculate output timestamps
            targets = targets.permute(0, 2, 1).reshape(B * S, self.output_len, 1)
            if self.use_stid_like_embeddings:
                stid = stid_features(B, S, self.output_len, targets_timestamps, self.spatial_emb, self.time_in_day_emb, self.day_in_week_emb)
            else:
                t = targets_timestamps.permute(0, 2, 1) if targets_timestamps is not None else None
                if self.use_tod:
                    tod_sin = torch.sin(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    tod_cos = torch.cos(2 * torch.pi * t[:, 0:1, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                if self.use_dow:
                    dow_sin = torch.sin(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
                    dow_cos = torch.cos(2 * torch.pi * t[:, 1:2, :]).expand(-1, S, -1).reshape(B * S, self.output_len, 1)
            
            speed_input = self.last_valid_model(inputs, 1).permute(0, 2, 1).reshape(B * S, 1, 1)
         
        else:
            t = targets_timestamps
            if self.use_tod:
                tod_sin = torch.sin(2 * torch.pi * t[:, :, 0:1])
                tod_cos = torch.cos(2 * torch.pi * t[:, :, 0:1])

            if self.use_dow:
                dow_sin = torch.sin(2 * torch.pi * t[:, :, 1:2])
                dow_cos = torch.cos(2 * torch.pi * t[:, :, 1:2])

            speed_input = self.last_valid_model(inputs, 1).reshape(B, 1, S)
        
        base = speed_input

        for i in range(self.output_len):
            teacher_forcing_ratio = self.__teacher_forcing_ratio(epoch)
            use_tf = torch.rand(speed_input.size(), device = speed_input.device) < teacher_forcing_ratio
            features = [speed_input]
            if self.use_stid_like_embeddings:
                features += [e[:, i:i+1, :] for e in stid]
            else:
                if self.use_tod:
                    features.append(tod_sin[:, i:i+1, :])
                    features.append(tod_cos[:, i:i+1, :])

                if self.use_dow:
                    features.append(dow_sin[:, i:i+1, :])
                    features.append(dow_cos[:, i:i+1, :])

            decoder_input = torch.cat(features, dim=-1) # one -> (B * S, 1, nr_features) / all -> (B, 1, nr_features)
        
            out, h = self.decoder(decoder_input, activations)
            prediction = self.fc(torch.cat([out, self.gate[i] * base], dim=-1))
            predictions.append(prediction)

            # prediction = one -> (B * S, 1, 1) / all -> (B, 1, 207)
            # speed_input = prediction or speed_input = targets[:, i:i+1, :]
            valid_targets = torch.where(targets[:, i:i+1, :] == 0.0, prediction, targets[:, i:i+1, :])
            speed_input = torch.where(use_tf, valid_targets, prediction)
            activations = h

        predictions = torch.cat(predictions, dim=-2)
        if self.input_size == 1:
            return predictions.reshape(B, S, self.output_len).permute(0, 2, 1)
        else:
            return predictions        
    
    def forward(self, inputs: torch.Tensor, inputs_timestamps: Optional[torch.Tensor] = None, targets: Optional[torch.Tensor] = None, targets_timestamps: Optional[torch.Tensor] = None, epoch: Optional[int] = None) -> torch.Tensor:
        if self.use_tod or self.use_dow:
            assert inputs_timestamps is not None and targets_timestamps is not None
            
        if self.teacher_forcing:
            if self.training:
                # we will use teacher forcing
                return self._forward_teacher_forcing(inputs, inputs_timestamps, targets, targets_timestamps)
            else:
                # autoregressive inference
                return self._forward_autoregressive(inputs, inputs_timestamps, targets_timestamps)
        elif self.scheduled_sampling:
            if self.training:
                # we will use scheduled sampling
                return self._forward_scheduled_sampling(inputs, inputs_timestamps, targets, targets_timestamps, epoch)
            else:
                # autoregressive inference
                return self._forward_autoregressive(inputs, inputs_timestamps, targets_timestamps)
        else:
            return self._forward_autoregressive(inputs, inputs_timestamps, targets_timestamps)