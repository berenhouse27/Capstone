from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


DROP_COLS = ['frame']      # frame index carries no pose information (and can leak clip start offsets)

#-------------------------------------------------------------------------------------------------------------------------------

def get_feature_cols(tables: list[pd.DataFrame]) -> list[str]:
    """Feature columns, taken from the first (training) table so every split uses the same order"""
    return [c for c in tables[0].columns if c not in DROP_COLS]

#-------------------------------------------------------------------------------------------------------------------------------

def compute_norm_stats(tables: list[pd.DataFrame], feature_cols: list[str]):
    """
    Per-feature mean / std over every frame of every clip. NaN is ignored.
    Call on the TRAIN tables only, then reuse for validation and test.
        return: (mean, std) as numpy arrays shaped (n_features,)
    """
    stacked = pd.concat([t[feature_cols] for t in tables]).to_numpy(dtype=np.float64)
    mean = np.nanmean(stacked, axis=0)
    mean = np.nan_to_num(mean, nan=0.0).astype(np.float32)       # a column that is NaN everywhere
 
    std = np.nanstd(stacked, axis=0)
    std = np.where(np.isnan(std) | (std < 1e-6), 1.0, std).astype(np.float32)

    return mean, std

#-------------------------------------------------------------------------------------------------------------------------------

class FencingDataset(Dataset):
    """
    One item = one clip.
        X: (T, n_features) float32, laid out as
              [0 : F]       standardized features, NaN -> 0 (the train mean)
              [F : 2F]      missing flags, 1 where the value was NaN        (only if add_mask)
              [last]        padding flag, 0 here, set to 1 by pad_clips_in_batch   (only if pad_flag)
        y: scalar long tensor
    """

    def __init__(self, tables, labels, feature_cols, mean, std, add_mask=False, pad_flag=True, names=None):
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.names = list(names) if names is not None else [str(i) for i in range(len(tables))]
        self.feature_cols = feature_cols
        self.add_mask = add_mask
        self.pad_flag = pad_flag
        self.n_features = len(feature_cols) * (2 if add_mask else 1) + (1 if pad_flag else 0)
        self.clips = []

        for table in tables:
            values = table[feature_cols].to_numpy(dtype=np.float32)
            missing = np.isnan(values)
            values = (values - mean) / std
            values[missing] = 0.0                                     # fill AFTER standardizing so it equals the mean
            parts = [values]
            if add_mask:
                parts.append(missing.astype(np.float32))
            if pad_flag:
                parts.append(np.zeros((len(values), 1), dtype=np.float32))
            clip = np.concatenate(parts, axis=1)
            self.clips.append(torch.from_numpy(clip))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        return self.clips[idx], self.labels[idx]

    @property
    def targets(self):
        return self.labels

#-------------------------------------------------------------------------------------------------------------------------------

def pad_clips_in_batch(batch, pad_flag=True):
    """
    Pad clips in a batch on the LEFT to the longest one, so every clip's last real frame sits at the final timestep.
    Returns (X, y) so the existing train / test steps work unchanged.
        X: (batch, T_max, n_features); if pad_flag, the last channel is 1 on padded frames
    """
    clips, labels = zip(*batch)
    T_max = max(len(clip) for clip in clips)
    X = torch.zeros(len(clips), T_max, clips[0].shape[1])
    for i, clip in enumerate(clips):
        n_pad = T_max - len(clip)
        X[i, n_pad:] = clip
        if pad_flag:
            X[i, :n_pad, -1] = 1.0
    return X, torch.stack(labels)

#-------------------------------------------------------------------------------------------------------------------------------

def class_weights(labels, n_classes: int = 3) -> torch.Tensor:
    """Inverse-frequency weights for nn.CrossEntropyLoss(weight=...)"""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)

#-------------------------------------------------------------------------------------------------------------------------------

def build_dataloaders(train, val, test, batch_size=16, seed=0, num_workers=0,
                      add_mask=False, pad_flag=True):
    """
        train / val / test: each a (tables, labels) tuple
        return: dict with datasets, loaders and the normalization stats (save these for inference)
    """
    feature_cols = get_feature_cols(train[0])
    mean, std = compute_norm_stats(train[0], feature_cols)

    datasets = {}
    for split_name, split in [('train', train), ('val', val), ('test', test)]:
        tables, labels, *rest = split
        datasets[split_name] = FencingDataset(tables, labels, feature_cols, mean, std,
                                            add_mask, pad_flag,
                                            names=rest[0] if rest else None)

    pad_clips = partial(pad_clips_in_batch, pad_flag=pad_flag)
    g = torch.Generator().manual_seed(seed)
    loaders = {
        'train': DataLoader(datasets['train'], batch_size=batch_size, shuffle=True,
                            collate_fn=pad_clips, generator=g, num_workers=num_workers),
        'val': DataLoader(datasets['val'], batch_size=batch_size, shuffle=False,
                          collate_fn=pad_clips, num_workers=num_workers),
        'test': DataLoader(datasets['test'], batch_size=batch_size, shuffle=False,
                           collate_fn=pad_clips, num_workers=num_workers),
    }
    return {'datasets': datasets, 
            'loaders': loaders,
            'feature_cols': feature_cols, 
            'mean': mean, 
            'std': std,
            'n_features': datasets['train'].n_features}