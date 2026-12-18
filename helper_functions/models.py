import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.nn.functional as F

from sklearn.metrics import f1_score

from timeit import default_timer as timer

from tqdm.auto import tqdm

import json
from pathlib import Path

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Model Helper Functions --------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def valid_mask(x):
    """x: (batch, T, features) whose last channel is the padding flag (1 = padded). Returns (batch, T) bool, True on real frames"""
    return x[:, :, -1] < 0.5

#-------------------------------------------------------------------------------------------------------------------------------

def view_indices(feature_cols):
    """Column positions for the left fencer, right fencer, and shared (fencer-independent) features"""
    L = [c for c in feature_cols if c.startswith('left_')]
    R = [c for c in feature_cols if c.startswith('right_')]
    assert [c[len('left_'):] for c in L] == [c[len('right_'):] for c in R], "left/right columns must pair up"
    S = [c for c in feature_cols if not c.startswith(('left_', 'right_'))]
    pos = {c: i for i, c in enumerate(feature_cols)}
    anti = [k for k, c in enumerate(S) if c in ('dy_apart', 'fwd_speed_diff')]   # flip sign when fencers swap
    return [pos[c] for c in L], [pos[c] for c in R], [pos[c] for c in S], anti

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Model Implementations ---------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            weight=self.weight,
            reduction="none"
        )

        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        return focal_loss.mean()

#-------------------------------------------------------------------------------------------------------------------------------
    
class ChannelNorm(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
    def forward(self, x):                      # x: (batch, ch, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)

#-------------------------------------------------------------------------------------------------------------------------------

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

#-------------------------------------------------------------------------------------------------------------------------------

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

#-------------------------------------------------------------------------------------------------------------------------------

class ResTCN(nn.Module):
    """Residual dilated conv stack with attention pooling over REAL frames. Receptive field = 127 frames"""

    def __init__(self, in_ch, hidden, dilations=(1, 2, 4, 8, 16, 32), kernel_size=3, block_dropout=0.15):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, hidden, 1)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size,
                          padding=d * (kernel_size - 1) // 2, dilation=d),
                ChannelNorm(hidden),
                nn.ReLU(),
                nn.Dropout1d(block_dropout),
            ) for d in dilations
        ])
        self.attn = nn.Linear(hidden, 1)

    def forward(self, x, mask):                       # x: (B, T, C), mask: (B, T) True on real frames
        m = mask.unsqueeze(1)                         # (B, 1, T)
        h = self.inp(x.transpose(1, 2)) * m
        for block in self.blocks:
            h = (h + block(h)) * m                    # residual; padded frames stay 0
        h = h.transpose(1, 2)                         # (B, T, H)
        a = self.attn(h).squeeze(-1).masked_fill(~mask, float('-inf')).softmax(dim=1)
        return (a.unsqueeze(-1) * h).sum(dim=1)       # (B, H)

#-------------------------------------------------------------------------------------------------------------------------------

class ResTCNClassifier(nn.Module):
    """Same interface as TCN: ResTCNClassifier(input_shape, hidden_units, output_shape)"""

    def __init__(self, input_shape, hidden_units, output_shape, dropout=0.3, **tcn_kwargs):
        super().__init__()
        # input_shape = N_FEATURES, which includes the pad-flag channel, so drop 1 for the real features
        self.enc = ResTCN(in_ch=input_shape - 1, hidden=hidden_units, **tcn_kwargs)
        self.classifier = nn.Sequential(nn.Dropout(dropout),
                                        nn.Linear(hidden_units, output_shape))

    def forward(self, x):                                # x: (batch, T, features + pad flag)
        mask = valid_mask(x)                             # (batch, T), True on real frames
        return self.classifier(self.enc(x[..., :-1], mask))

#-------------------------------------------------------------------------------------------------------------------------------

class ROWNet(nn.Module):
    """
    Scores each fencer in the context of the other, then compares the scores.
    Expects pad_flag=True (last channel) and the tables with the right fencer's direction swapped.
    Swapping the two fencers exactly swaps the left/right logits.
    """

    def __init__(self, feature_cols, hidden=24, dropout=0.3, block_dropout=0.15):
        super().__init__()
        L, R, S, anti = view_indices(feature_cols)
        for name, idx in [('left_idx', L), ('right_idx', R), ('shared_idx', S)]:
            self.register_buffer(name, torch.tensor(idx, dtype=torch.long))
        sign = torch.ones(len(S))
        sign[anti] = -1.0
        self.register_buffer('sign', sign)

        self.enc = ResTCN(in_ch=2 * len(L) + len(S), hidden=hidden, block_dropout=block_dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.k = nn.Parameter(torch.tensor(1.0))      # how sharply a score gap pushes away from "simul"
        self.c = nn.Parameter(torch.tensor(0.0))      # base simul logit

    def score(self, me, opp, shared, mask):
        h = self.enc(torch.cat([me, opp, shared], dim=-1), mask)
        return self.head(h).squeeze(-1)

    def forward(self, x):                             # x: (B, T, F + 1)
        mask = valid_mask(x)
        L, R, S = x[..., self.left_idx], x[..., self.right_idx], x[..., self.shared_idx]
        sL = self.score(L, R, S, mask)                # left fencer's case
        sR = self.score(R, L, S * self.sign, mask)    # same function, roles swapped
        d = sL - sR                                   # flips sign when the fencers swap
        simul = self.c - F.softplus(self.k) * d.abs() # simul = no clear priority
        return torch.stack([d, -d, simul], dim=-1)    # [left, right, simul]


#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Saving/Loading Results --------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def new_results() -> dict:

    RESULT_KEYS = ["train_loss", "train_acc", "train_f1",
               "val_loss", "val_acc", "val_f1", "train_time"]
    
    results = {key: [] for key in RESULT_KEYS}
    results["epochs"] = 0
    return results

#-------------------------------------------------------------------------------------------------------------------------------

def save_and_load_history(path: Path, results=None, overwrite=False):

    path.parent.mkdir(parents=True, exist_ok=True)

    if overwrite and results:
        with path.open("w") as f:
            json.dump(results, f, indent=4)
        return results

    combined_results = new_results()

    if path.is_file():
        with path.open("r") as f:
            combined_results.update(json.load(f))      # missing keys keep their defaults

    if results:
        for key, value in results.items():
            combined_results[key] += value

    with path.open("w") as f:
        json.dump(combined_results, f, indent=4)

    return combined_results

#-------------------------------------------------------------------------------------------------------------------------------

def save_model_state(model, optimizer, epoch, model_save_path: Path, scheduler=None, extra: dict = None):

    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
    }
    if extra:
        checkpoint.update(extra)

    tmp_path = model_save_path.with_suffix('.tmp')
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(model_save_path)                  # atomic swap


#-------------------------------------------------------------------------------------------------------------------------------

def load_checkpoint(model, model_path: Path, device, optimizer=None, scheduler=None):
    if not model_path.exists():
        return 0, 0.0

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer and checkpoint['optimizer_state_dict']:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint["epoch"] + 1
    
    best_score = checkpoint.get("best_score", 0.0)

    print(f"Loading model from epoch {start_epoch}")

    return start_epoch, best_score

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Training ----------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def train_step(model, dataloader, loss_fn, optimizer, device, max_grad_norm: float = 1.0):
    model.train()

    total_loss, correct, n_samples = 0.0, 0, 0
    all_preds, all_targets = [], []

    for X, y in tqdm(dataloader, desc="Train Step", leave=False):
        X, y = X.to(device), y.to(device)               # X: (batch, T, features), y: (batch,)

        optimizer.zero_grad()
        logits = model(X)
        loss = loss_fn(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        preds = logits.argmax(dim=1)                    # softmax isn't needed for argmax
        total_loss += loss.item() * len(y)
        correct += (preds == y).sum().item()
        n_samples += len(y)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    f1 = f1_score(torch.cat(all_targets).numpy(), torch.cat(all_preds).numpy(),
                  average="macro", zero_division=0)

    average_loss = total_loss / n_samples
    percent_correct = correct / n_samples

    return average_loss, percent_correct, f1

#-------------------------------------------------------------------------------------------------------------------------------

# Test step function
def test_step(model, dataloader, loss_fn, device, return_preds: bool = False):
    model.eval()

    total_loss, correct, n_samples = 0.0, 0, 0
    all_preds, all_targets = [], []

    with torch.inference_mode():
        for X, y in tqdm(dataloader, desc="Eval Step", leave=False):
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * len(y)
            correct += (preds == y).sum().item()
            n_samples += len(y)
            all_preds.append(preds.cpu())
            all_targets.append(y.cpu())

    all_preds, all_targets = torch.cat(all_preds), torch.cat(all_targets)
    f1 = f1_score(all_targets.numpy(), all_preds.numpy(), average="macro", zero_division=0)

    average_loss = total_loss / n_samples
    percent_correct = correct / n_samples

    if return_preds:
        return average_loss, percent_correct, f1, all_preds, all_targets
    return average_loss, percent_correct, f1

#-------------------------------------------------------------------------------------------------------------------------------

def train(model: torch.nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          val_dataloader: torch.utils.data.DataLoader,
          loss_fn: torch.nn.Module,
          optimizer: torch.optim.Optimizer,
          epochs: int,
          device,
          model_path: Path,
          save: bool,
          scheduler=None,
          patience: int = 15):

    result_path = model_path.parent / f"{model_path.parent.stem}.json"
    best_path = model_path.with_name(f"{model_path.stem}_best.pt")

    history = new_results()
    start_epoch, best_score = 0, 0.0

    # Resume: load weights, then trim the saved history to the epoch we resume from
    if save:
        start_epoch, best_score = load_checkpoint(model, model_path, device, optimizer=optimizer, scheduler=scheduler)
        if start_epoch > 0 and result_path.is_file():
            previous = save_and_load_history(path=result_path)
            for key, value in previous.items():
                if key in history and isinstance(value, list):
                    history[key] = value[:start_epoch]
            history["epochs"] = start_epoch

    epochs_without_improvement = 0
    last_time = timer()

    for epoch in tqdm(range(start_epoch, start_epoch + epochs), desc="Epochs"):
        train_loss, train_acc, train_f1 = train_step(model=model,
                                                     dataloader=train_dataloader,
                                                     loss_fn=loss_fn,
                                                     optimizer=optimizer,
                                                     device=device)

        val_loss, val_acc, val_f1 = test_step(model=model,
                                              dataloader=val_dataloader,
                                              loss_fn=loss_fn,
                                              device=device)

        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        print(f"Epoch: {epoch} | Train loss: {train_loss:0.4f}, acc: {train_acc:0.4f}, F1: {train_f1:0.4f} "
              f"| Val loss: {val_loss:0.4f}, acc: {val_acc:0.4f}, F1: {val_f1:0.4f}")

        now = timer()
        for key, value in [("train_loss", train_loss), ("train_acc", train_acc), ("train_f1", train_f1),
                           ("val_loss", val_loss), ("val_acc", val_acc), ("val_f1", val_f1),
                           ("train_time", now - last_time)]:
            history[key].append(value)
        history["epochs"] += 1
        last_time = now

        # Track the best epoch by validation macro F1
        if val_f1 > best_score:
            best_score = val_f1
            epochs_without_improvement = 0
            if save:
                save_model_state(model, optimizer, epoch, best_path, scheduler, extra={"best_score": best_score})
        else:
            epochs_without_improvement += 1

        if save:
            save_model_state(model, optimizer, epoch, model_path, scheduler, extra={"best_score": best_score})
            save_and_load_history(path=result_path, results=history, overwrite=True)

        if (patience is not None) and (epochs_without_improvement >= patience):
            print(f"Early stopping at epoch {epoch}: no validation F1 improvement for {patience} epochs")
            break

    return history

#-------------------------------------------------------------------------------------------------------------------------------
