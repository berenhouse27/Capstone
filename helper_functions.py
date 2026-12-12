import torch
from torch.amp import autocast, GradScaler
from torchmetrics import ConfusionMatrix

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from mlxtend.plotting import plot_confusion_matrix
import numpy as np

from pathlib import Path
import shutil

import re

import random

from tqdm.auto import tqdm

from timeit import default_timer as timer

import json

from sklearn.metrics import f1_score, accuracy_score

from load_data import build_dataloaders, class_weights

import math

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Splitting / Sampling Data -----------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def split_data(data_folder: Path,
               output_folder: Path,
               train_p: float,
               test_p: float,
               seed: int = 0) -> dict:
    """
    Split clip folders into train / test / validation, keeping each clip with its mirrored copy
        data_folder: folder containing one subfolder per class, each holding clip folders
        output_folder: where train/, test/ and validation/ are created (must not exist yet)
        train_p: fraction of groups for training
        test_p: fraction of groups for testing. Whatever is left over goes to validation
        seed: random seed, so the split can be reproduced

        return: dict of {split name: list of 'class/clip' strings}
    """
    if train_p + test_p > 1:
        raise ValueError("train_p + test_p must be at most 1")

    rng = random.Random(seed)
    output_folder.mkdir(parents=True)

    # Collect clips, grouped by original clip. Each group is stratified by its original class
    groups_by_class = {}                                   # {original class: {group key: [clip folders]}}
    for class_dir in sorted(p for p in data_folder.iterdir() if p.is_dir()):
        for clip_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            key = clip_dir.name
            original_class = re.match(r'(left|right|simul)', key)
            original_class = original_class.group(1) if original_class else class_dir.name
            groups_by_class.setdefault(original_class, {}).setdefault(key, []).append(clip_dir)

    splits = {'train': [], 'test': [], 'validation': []}

    for original_class, groups in groups_by_class.items():
        keys = sorted(groups)
        rng.shuffle(keys)

        n = len(keys)
        n_test = round(n * test_p)
        n_val = round(n * (1 - train_p - test_p))
        n_train = n - n_test - n_val

        assignment = {'train': keys[:n_train],
                      'test': keys[n_train:n_train + n_test],
                      'validation': keys[n_train + n_test:]}

        for split, split_keys in assignment.items():
            for key in split_keys:
                for clip_dir in groups[key]:
                    dest = output_folder / split / clip_dir.parent.name / clip_dir.name
                    shutil.copytree(clip_dir, dest)
                    splits[split].append(f'{clip_dir.parent.name}/{clip_dir.name}')

    for split, clips in splits.items():
        print(f"{split:<11}: {len(clips)} clips")

    return splits

#-------------------------------------------------------------------------------------------------------------------------------

def load_split(split_dir: Path):
    """
    Load every clip table in a split folder
        split_dir: folder like split_data/train, containing class folders of clip folders

        return: tuple of (list of DataFrames, list of integer labels, list of clip names)
    """

    CLASS_NAMES = ['left', 'right', 'simul']
    CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


    tables, labels, clip_names = [], [], []

    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for clip_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            table = pd.read_csv(clip_dir / f'{clip_dir.name}_frames.csv')
            table = table.sort_values('frame').reset_index(drop=True)
            table = table.loc[:, ~table.columns.str.endswith('_observed')]     # flags are rebuilt from NaN below

            tables.append(table)
            labels.append(CLASS_TO_IDX[class_dir.name])
            clip_names.append(clip_dir.name)

    return tables, labels, clip_names, CLASS_TO_IDX

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Miscellaneous -----------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def print_train_time(start_timer, end_timer, device):
  total_time = end_timer - start_timer
  print(f"Trained in {total_time:0.6f} seconds on {device}")
  return total_time

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Evaluating Model --------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def predict_clips(model, dataset, class_names, device, n=3, plot=True,
                  return_details=False, max_cols=3):
    
    k = len(dataset) if n is None else min(n, len(dataset))
    indices = random.sample(range(len(dataset)), k=k)

    names = getattr(dataset, 'names', None)
    records = []

    if plot:
        ncols = min(len(indices), max_cols)
        nrows = math.ceil(len(indices) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3 * nrows), squeeze=False)
        axes = axes.flatten()

    model.to(device)
    model.eval()

    with torch.inference_mode():
        for k, i in enumerate(indices):
            X, y = dataset[i]
            probs = torch.softmax(model(X.unsqueeze(0).to(device)), dim=1).squeeze(0).cpu()
            pred, actual = probs.argmax().item(), y.item()
            clip_id = names[i] if names is not None else str(i)

            records.append({
                'clip_id': clip_id, 'index': i,
                'actual': class_names[actual], 'predicted': class_names[pred],
                'correct': int(pred == actual),
                **{f'p_{class_name}': probs[j].item() for j, class_name in enumerate(class_names)},
            })

            if plot:
                colors = ['lightgray'] * len(class_names)
                colors[actual] = 'tab:green'
                if pred != actual:
                    colors[pred] = 'tab:red'

                ax = axes[k]
                ax.bar(class_names, probs.numpy(), color=colors)
                ax.set_ylim(0, 1)
                ax.set_title(f"{clip_id}\nPred: {class_names[pred]} | Actual: {class_names[actual]}", fontsize=9)

    if plot:
        for ax in axes[len(indices):]:     # hide unused axes in the last row
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    if return_details:
        return pd.DataFrame(records)
    
    return records

#-------------------------------------------------------------------------------------------------------------------------------

def plot_loss_curves(results: dict[str, list[float]]):

    print
    epochs = range(len(results["train_loss"]))
    best_epoch = int(np.argmax(results["val_f1"]))

    plt.figure(figsize=(18, 5))

    for i, (title, train_key, val_key) in enumerate([
        ("Loss", "train_loss", "val_loss"),
        ("Accuracy", "train_acc", "val_acc"),
        ("Macro F1", "train_f1", "val_f1"),
    ]):
        plt.subplot(1, 3, i + 1)
        plt.plot(epochs, results[train_key], label=train_key)
        plt.plot(epochs, results[val_key], label=val_key)
        plt.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
        plt.title(title)
        plt.xlabel("Epochs")
        plt.legend()

    plt.tight_layout()
    plt.show()
  
#-------------------------------------------------------------------------------------------------------------------------------

def compare_loss_curves(model_results: dict[str, dict]):
    panels = [("Train Loss", "train_loss"),
              ("Validation Loss", "val_loss"),
              ("Validation Accuracy", "val_acc"),
              ("Validation Macro F1", "val_f1")]

    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    for name, result in model_results.items():
        df = pd.DataFrame(result)
        for ax, (title, key) in zip(axs.flat, panels):
            ax.plot(range(len(df)), df[key], label=name)

    for ax, (title, _) in zip(axs.flat, panels):
        ax.set_title(title)
        ax.set_xlabel("Epochs")
        ax.legend()

    plt.tight_layout()
    plt.show()

#-------------------------------------------------------------------------------------------------------------------------------

def make_predictions(model, dataloader, device, return_probs: bool = False):
    """
    Run the model over a dataloader
        return: tuple of (predictions, true labels), plus probabilities if return_probs is True
    """
    model.to(device)
    model.eval()

    preds, targets, probs = [], [], []

    with torch.inference_mode():
        for X, y in tqdm(dataloader, desc="Making predictions..."):
            logits = model(X.to(device))
            preds.append(logits.argmax(dim=1).cpu())
            targets.append(y)
            if return_probs:
                probs.append(torch.softmax(logits, dim=1).cpu())

    preds, targets = torch.cat(preds), torch.cat(targets)
    if return_probs:
        return preds, targets, torch.cat(probs)
    return preds, targets

#-------------------------------------------------------------------------------------------------------------------------------

def plot_conf_matrix(model, dataloader, class_names, device):
    preds, targets = make_predictions(model, dataloader, device)

    cm = confusion_matrix(targets.numpy(), preds.numpy(), labels=list(range(len(class_names))))

    fig, ax = plot_confusion_matrix(conf_mat=cm,
                                    class_names=class_names,
                                    show_absolute=True,
                                    show_normed=True,          # row percentages: share of each true class
                                    figsize=(8, 6))

    print(classification_report(targets.numpy(), preds.numpy(),
                                labels=list(range(len(class_names))),
                                target_names=class_names, zero_division=0))

#-------------------------------------------------------------------------------------------------------------------------------

def aggregate_experiment_seeds(experiment_results, cutoff=True, min_epochs=15):

    seed_dfs = {}

    for seed, results in experiment_results.items():
        if results["epochs"] < min_epochs:
            continue

        df = pd.DataFrame({
            key: value
            for key, value in results.items()
            if key != "epochs"
        })

        seed_dfs[seed] = df

    if not seed_dfs:
        raise ValueError("No seeds meet the minimum epoch requirement.")

    if cutoff:
        cutoff_epoch = min(len(df) for df in seed_dfs.values())
        seed_dfs = {
            seed: df.iloc[:cutoff_epoch]
            for seed, df in seed_dfs.items()
        }

    combined = pd.concat(seed_dfs, names=["seed", "epoch"])

    aggregated_results = combined.groupby(level="epoch").agg(["mean", "std"])

    return aggregated_results

#-------------------------------------------------------------------------------------------------------------------------------

def compare_aggregated_results(aggregates, experiment_names=None):
    metrics = [
        ("train_loss", "Training Loss"),
        ("train_acc", "Training Accuracy"),
        ("train_f1", "Training Macro F1"),
        ("val_loss", "Validation Loss"),
        ("val_acc", "Validation Accuracy"),
        ("val_f1", "Validation Macro F1")
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, (metric, title) in zip(axes, metrics):

        for experiment_name, results in aggregates.items():

            if (experiment_names != None) and (experiment_name not in experiment_names):
                continue

            epochs = results.index

            mean = results[(metric, "mean")]
            std = results[(metric, "std")]

            line, = ax.plot(
                epochs,
                mean,
                label=experiment_name
            )

            ax.fill_between(
                epochs,
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.15
            )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    
#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Saving / Loading Results ------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def new_results() -> dict:

    RESULT_KEYS = ["train_loss", "train_acc", "train_f1",
               "val_loss", "val_acc", "val_f1", "train_time"]
    
    results = {key: [] for key in RESULT_KEYS}
    results["epochs"] = 0
    return results

#-------------------------------------------------------------------------------------------------------------------------------

def save_and_load_results(path: Path, results=None, overwrite=False):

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
#----------------------------- Training and Testing ----------------------------------------------------------------------------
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
            previous = save_and_load_results(path=result_path)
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
            save_and_load_results(path=result_path, results=history, overwrite=True)

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}: no validation F1 improvement for {patience} epochs")
            break

    return history

#-------------------------------------------------------------------------------------------------------------------------------
