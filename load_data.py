from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F 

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

def pool_side_stats(feature_cols, mean, std):
    idx = {c: i for i, c in enumerate(feature_cols)}
    for c, i in idx.items():
        if c.startswith('left_'):
            j = idx.get('right_' + c[len('left_'):])
            if j is not None:
                m = (mean[i] + mean[j]) / 2
                var = (std[i]**2 + std[j]**2) / 2 + ((mean[i] - mean[j]) / 2)**2
                mean[i] = mean[j] = m
                std[i] = std[j] = np.sqrt(var)
    return mean, std

#-------------------------------------------------------------------------------------------------------------------------------

class FencingDataset(Dataset):
    """
    One item = one clip.
        X: (T, n_features) float32, laid out as
              [0 : F]       standardized features (clipped to +-5), NaN -> 0 (the train mean)
              [last]        padding flag, 0 here, set to 1 by pad_clips_in_batch   (only if pad_flag)
        y: scalar long tensor
    If augment=True (train split only), each access returns a freshly altered copy of the clip.
    """

    def __init__(self, tables, labels, feature_cols, mean, std, pad_flag=True, names=None, augment=False):
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.names = list(names) if names is not None else [str(i) for i in range(len(tables))]
        self.feature_cols = feature_cols
        self.pad_flag = pad_flag
        self.augment = augment
        self.n_features = len(feature_cols) + (1 if pad_flag else 0)

        # Continuous channels only: the binary *_missing flags shouldn't get noise.
        # Valid indices because the features come first in the clip layout.
        self.cont_cols = torch.tensor([i for i, c in enumerate(feature_cols)
                                       if not c.endswith('_missing')])
        self.clips = []

        for table in tables:
            values = table[feature_cols].to_numpy(dtype=np.float32)
            missing = np.isnan(values)
            values = (values - mean) / std
            values = np.clip(values, -5, 5)                           
            values[missing] = 0.0                                     # fill AFTER standardizing so it equals the mean
            parts = [values]
            if pad_flag:
                parts.append(np.zeros((len(values), 1), dtype=np.float32))
            clip = np.concatenate(parts, axis=1)
            self.clips.append(torch.from_numpy(clip))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        clip = self.clips[idx]
        label = self.labels[idx]
        if self.augment:
            if np.random.rand() < 0.5: 
                clip = self._mirror(clip)

                if label == 'left':
                    label = 'right'
                elif label == 'right':
                    label = 'left'
            
            clip = self._augment(clip)  
                                              # stored clip is never modified
        return clip, label
    

    def _mirror(self, clip):
        x = clip.clone()

        # Swap left and right feature columns
        for i, col in enumerate(self.feature_cols):
            if col.startswith("left_"):
                counterpart = "right_" + col[len("left_"):]

                if counterpart in self.feature_cols:
                    j = self.feature_cols.index(counterpart)
                    x[:, i], x[:, j] = clip[:, j].clone(), clip[:, i].clone()

        return x

    def _augment(self, clip):
        x = clip.clone()

        # 1. Drop part of the idle start (clips begin at the en-garde position)
        cut = int(np.random.uniform(0, 0.15) * len(x))
        if len(x) - cut >= 12:
            x = x[cut:]

        # # 2. Mild time stretch (velocity features are not rescaled, so keep the range small)
        # new_T = max(12, int(round(len(x) * np.random.uniform(0.9, 1.1))))
        # x = F.interpolate(x.T.unsqueeze(0), size=new_T,
        #                   mode='linear', align_corners=False).squeeze(0).T

        # 3. Jitter on continuous channels only
        x[:, self.cont_cols] += 0.05 * torch.randn(len(x), len(self.cont_cols))

        # 4. Randomly zero ~10% of channels for the whole clip
        x = x * (torch.rand(x.shape[1]) > 0.1).float()

        return x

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

def build_dataloader(data, batch_size=16, seed=0, pad_flag=True, augment=False):

    feature_cols = get_feature_cols(data[0])

    mean, std = compute_norm_stats(data[0], feature_cols)
    mean, std = pool_side_stats(feature_cols=feature_cols, mean=mean, std=std)

    
    tables, labels, names = data

    dataset = FencingDataset(tables, labels, feature_cols, mean, std,
                                pad_flag,
                                names=names,
                                augment=augment)   

    pad_clips = partial(pad_clips_in_batch, pad_flag=pad_flag)
    g = torch.Generator().manual_seed(seed)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    return {'dataset': dataset,
            'loader': dataloader,
            'feature_cols': feature_cols,
            'mean': mean,
            'std': std,
            'n_features': dataset.n_features}

#-------------------------------------------------------------------------------------------------------------------------------

def build_dataloaders(train, val, test, batch_size=16, seed=0, num_workers=0,
                      pad_flag=True, augment_train=False):               
    """
        train / val / test: each a (tables, labels, names) tuple
        return: dict with datasets, loaders and the normalization stats (save these for inference)
    """
    feature_cols = get_feature_cols(train[0])

    mean, std = compute_norm_stats(train[0], feature_cols)
    mean, std = pool_side_stats(feature_cols=feature_cols, mean=mean, std=std)

    datasets = {}
    for split_name, split in [('train', train), ('val', val), ('test', test)]:
        tables, labels, *rest = split
        datasets[split_name] = FencingDataset(tables, labels, feature_cols, mean, std,
                                              pad_flag,
                                              names=rest[0] if rest else None,
                                              augment=(split_name == 'train' and augment_train))   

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