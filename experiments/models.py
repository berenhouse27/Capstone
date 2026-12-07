import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class baseline_regression():
    def __init__(self, last_n=30, C=0.1):
        self.last_n = last_n
        self.model = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(max_iter=2000,
                               C=C,
                               class_weight='balanced')
        )

    def summarize(self, clip_dataframe):
        # One row of summary stats per clip, from the last `last_n` frames
        d = clip_dataframe.drop(columns=['frame']).iloc[-self.last_n:]
        return pd.concat([
            d.mean().add_suffix('_mean'),
            d.std().add_suffix('_std'),
            d.min().add_suffix('_min'),
            d.max().add_suffix('_max'),
            d.ffill().iloc[-1].add_suffix('_last'),
        ])

    def make_table(self, clips):
        return pd.DataFrame([self.summarize(clip) for clip in clips])

    def fit(self, clips, labels):
        X = self.make_table(clips)
        self.columns_ = list(X.columns)
        self.model.fit(X, labels)
        return self

    def predict(self, clips):
        X = self.make_table(clips)[self.columns_]
        return self.model.predict(X)


def valid_mask(x):
    """x: (batch, T, features) whose last channel is the padding flag (1 = padded). Returns (batch, T) bool, True on real frames"""
    return x[:, :, -1] < 0.5


class ChannelNorm(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
    def forward(self, x):                      # x: (batch, ch, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)

    
class TCN(nn.Module):
    """Expects the dataset to be built with pad_flag=True (last input channel = padding flag)"""

    def __init__(self, input_shape, hidden_units, output_shape, kernel_size=3, dropout=0.3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd so padding keeps the clip length"

        def block(in_ch, out_ch, dilation):
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size,
                          padding=dilation * (kernel_size - 1) // 2, dilation=dilation),
                ChannelNorm(out_ch),
                nn.ReLU(),
            )

        # Dilations 1, 2, 4, 4 widen the window of frames each layer sees
        self.blocks = nn.ModuleList([
            block(input_shape, hidden_units, 1),
            block(hidden_units, hidden_units, 2),
            block(hidden_units, hidden_units * 2, 4),
            block(hidden_units * 2, hidden_units * 2, 4),
        ])

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_units * 2, output_shape),
        )

    def forward(self, x):                                   # x: (batch, T, features)
        mask = valid_mask(x).unsqueeze(1)                   # (batch, 1, T)
        x = x.transpose(1, 2) * mask                        # Conv1d wants (batch, features, T); zero the padded frames

        for block in self.blocks:
            x = block(x) * mask                             # keep padded frames at 0 so they can't leak into real ones

        x = x.masked_fill(~mask, float('-inf')).amax(dim=2) # strongest response over REAL frames only
        return self.classifier(x)


class GRU(nn.Module):
    """Expects the dataset to be built with pad_flag=True, and padding at the START (left) of each clip"""

    def __init__(self, input_shape, hidden_units, output_shape, dropout=0.3):
        super().__init__()

        self.gru = nn.GRU(input_size=input_shape,
                          hidden_size=hidden_units,
                          num_layers=1,
                          batch_first=True,         # input is (batch, T, features)
                          bidirectional=True)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_units * 2, output_shape),   # x2 because bidirectional
        )

    def forward(self, x):                                # x: (batch, T, features), left-padded
        T = x.size(1)
        time = torch.arange(T, device=x.device).unsqueeze(0)       # (1, T)
        lengths = valid_mask(x).sum(dim=1)                         # real frames per clip, (batch,)
        n_pad = T - lengths

        # pack_padded_sequence needs real frames FIRST, so shift each clip back to the start
        # (frames past each clip's length repeat the last frame; packing ignores them)
        idx = (time + n_pad.unsqueeze(1)).clamp(max=T - 1)
        x = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(2)))
        valid = time < lengths.unsqueeze(1)                        # (batch, T), True on real frames

        # Packing makes the GRU skip padded frames, so both directions only ever see real data
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)   # (batch, T, hidden*2)

        # Mean over real frames only
        out = (out * valid.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)
        return self.classifier(out)