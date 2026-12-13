import torch

import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report
from mlxtend.plotting import plot_confusion_matrix

import numpy as np
import pandas as pd

from tqdm.auto import tqdm

import random

import math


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
                ax.set_ylim(0, 1.19)  
                bars = ax.bar(class_names, probs.numpy(), color=colors)
                ax.bar_label(bars, fmt=lambda v: f"{v:.2%}", padding=3)
                ax.set_title(f"{clip_id}\nPredicted: {class_names[pred]} \nActual: {class_names[actual]}", fontsize=9)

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

def compare_aggregated_curves(aggregates, experiment_names=None):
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

def plot_agg_curves(experiment_name, results):

    epochs = results.index + 1
    best_epoch = int(results[("val_f1", "mean")].idxmax()) + 1

    metrics = [
        ("Loss", "train_loss", "val_loss"),
        ("Accuracy", "train_acc", "val_acc"),
        ("Macro F1", "train_f1", "val_f1")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    plt.suptitle(experiment_name, fontsize=20)

    for ax, (title, train_key, val_key) in zip(axes, metrics):

        for key, label in [
            (train_key, "Training"),
            (val_key, "Validation")
        ]:
            mean = results[(key, "mean")]
            std = results[(key, "std")]

            line, = ax.plot(epochs, mean, label=label)

            ax.fill_between(
                epochs,
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.15
            )

        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            label=f"Best epoch ({best_epoch})"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()