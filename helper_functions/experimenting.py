import torch
from torch import nn

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, accuracy_score

from pathlib import Path
import json

import random

import copy

from IPython.display import clear_output

#-------------------------------------------------------------------------------------------------------------------------------

from .model_functions import (ROWNet, ResTCNClassifier, FocalLoss, load_checkpoint, train)

from .load_data import class_weights, build_dataloaders

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Building Components -----------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def build_model(config, feature_cols, device='cpu'):
    if config['model'] == 'rownet':
        return ROWNet(
            feature_cols,
            hidden=config["hidden"],
            dropout=config["dropout"],
            block_dropout=config["block_dropout"]
        ).to(device)

    elif config['model'] == 'restcn':
        return ResTCNClassifier(input_shape=len(feature_cols) + 1,
                                hidden_units=config['hidden'],
                                output_shape=3,
                                dropout=config['dropout'],
                                block_dropout=config['block_dropout']).to(device)

    else:
        print('Model in config is not implemented')

#-------------------------------------------------------------------------------------------------------------------------------

def build_loss(config, train_labels, device='cpu'):

    weights = class_weights(train_labels).to(device)

    loss_type = config["loss"]

    if loss_type == "weighted_ce":
        return nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=config['label_smoothing']
        )

    elif loss_type == "standard_ce":
        return nn.CrossEntropyLoss()

    elif loss_type == "weighted_ce_no_smooth":
        return nn.CrossEntropyLoss(weight=weights)

    elif loss_type == "focal_loss":
        return FocalLoss(gamma=config['gamma'])

    elif loss_type == "weighted_focal":
        return FocalLoss(weight=weights, gamma=config['gamma'])

    else:
        raise ValueError(f"Unknown loss: {loss_type}")

#-------------------------------------------------------------------------------------------------------------------------------

def build_scheduler(optimizer, config):
    if config["scheduler"] == 'reduce_on_plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=config["scheduler_patience"],
                min_lr=1e-5
            )
    else:
        print("Scheduler not implemented")
        return None

    return scheduler

#-------------------------------------------------------------------------------------------------------------------------------

def build_optimizer(model, config):

    if config['optimizer'] == 'AdamW':
        optimizer = torch.optim.AdamW(
                            model.parameters(),
                            lr=config["lr"],
                            weight_decay=config["weight_decay"]
                        ) 
    
    elif config['optimizer'] == 'Adam':
        optimizer = torch.optim.Adam(
                            model.parameters(),
                            lr=config["lr"],
                            weight_decay=config["weight_decay"]
                        ) 
            
    else:
        print('OPTIMIZER NOT IMPLEMENTED')

    return optimizer

#-------------------------------------------------------------------------------------------------------------------------------

def build_training_components(model, config, train_labels, device='cpu'):
    optimizer = build_optimizer(model, config)

    if config["scheduler"]:
        scheduler = build_scheduler(optimizer, config)
    else:
        scheduler = None

    loss_fn = build_loss(config, train_labels, device=device)

    return optimizer, scheduler, loss_fn

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Running Experiments -----------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

#-------------------------------------------------------------------------------------------------------------------------------

def evaluate_model(model, dataloader, device='cpu'):
    model.eval()

    predictions = []
    targets = []

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device)

            logits = model(X)
            preds = logits.argmax(dim=1)

            predictions.extend(preds.cpu().numpy())
            targets.extend(y.numpy())

    return {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    }

#-------------------------------------------------------------------------------------------------------------------------------

def run_experiment(config, seed, experiment_name, split_data, device='cpu', skip_existing_exp = True):
    set_seed(seed)

    run_dir = Path("experiments") / experiment_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build dataloaders
    data = build_dataloaders(
        train=split_data["train"],
        val=split_data["val"],
        batch_size=config["batch_size"],
        seed=seed,
        augment_train=config["augment_train"]
    )

    train_loader = data["loaders"]["train"]
    val_loader = data["loaders"]["val"]

    # Build model and training components
    model = build_model(config=config, feature_cols=data["feature_cols"], device=device)

    optimizer, scheduler, loss_fn = build_training_components(
        model,
        config,
        split_data["train"][1]
    )

    checkpoint_path = run_dir / "checkpoint.pt"
    result_json = run_dir / f'{run_dir.name}.json'

    if skip_existing_exp and result_json.is_file():
        print(f'SKIPPED TRAINING: {experiment_name} seed {seed}')
        with result_json.open('r') as f:
            history = json.load(f)
    
    else:
        history = train(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=config["epochs"],
            device=device,
            model_path=checkpoint_path,
            save=True,
            patience=config["early_stopping_patience"]
        )


    # Load best validation checkpoint.
    # If no best checkpoint exists, use the final checkpoint.
    best_path = checkpoint_path.with_name("checkpoint_best.pt")
    selected_path = best_path if best_path.exists() else checkpoint_path

    load_checkpoint(
        model=model,
        model_path=selected_path,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler
    )

    # Evaluate on validation data
    metrics = evaluate_model(model=model, dataloader=val_loader, device=device)

    clear_output(wait=True)

    return {
        "experiment": experiment_name,
        "seed": seed,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "best_epoch": int(np.argmax(history["val_f1"])),
        "training_time": sum(history['train_time']),
        "epochs": history['epochs'],
        "config": copy.deepcopy(config)
    }

#-------------------------------------------------------------------------------------------------------------------------------

def run_sweep(baseline, experiments, split_data, seeds=(11, 22, 33), device='cpu', skip_existing_exp=True):

    results = []

    for experiment_name, overrides in experiments.items():
        config = {**baseline, **overrides}

        f1_scores = []
        epochs = []
        current_mean_f1 = 0
        current_mean_epochs = 0

        for seed in seeds:  
            print(f"\nCurrent Experiment: {experiment_name} | Mean F1: {current_mean_f1:0.5f} | Mean Epochs: {current_mean_epochs:0.2f}")
            print(f"\nCurrent Seed: {seed}")

            result = run_experiment(
                config=config,
                seed=seed,
                experiment_name=experiment_name,
                split_data=split_data,
                device=device,
                skip_existing_exp=skip_existing_exp
            )

            results.append(result)

            f1_scores.append(result['val_macro_f1'])
            epochs.append(result['epochs'])

            current_mean_f1 = np.mean(f1_scores)
            current_mean_epochs = np.mean(epochs)

        config_path = Path(f'experiments/{experiment_name}/{experiment_name}_config.json')
        with config_path.open('w') as f:
            json.dump(config, f, indent=2)


    return pd.DataFrame(results)

#-------------------------------------------------------------------------------------------------------------------------------

def summarize_results(results):
    summary = (
        results.groupby("experiment")
        .agg(
            mean_f1=("val_macro_f1", "mean"),
            std_f1=("val_macro_f1", "std"),
            mean_accuracy=("val_accuracy", "mean"),
            std_accuracy=("val_accuracy", "std"),
            mean_time=("training_time", "mean")
        )
        .sort_values("mean_f1", ascending=False)
    )

    return summary


#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Loading Seeds -----------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def rank_seeds(experiment_name):
    experiment_folder = Path(f'experiments/{experiment_name}')
    seeds = []
    for seed in experiment_folder.iterdir():
        if not seed.is_dir():
            continue

        result_path = seed / f'{seed.name}.json'
        with result_path.open('r') as f:
            seed_results = json.load(f)

        best_val_f1 = max(seed_results['val_f1'])

        seeds.append((seed, best_val_f1))

    seeds.sort(key=lambda seed: seed[1], reverse=True)

    return seeds

#-------------------------------------------------------------------------------------------------------------------------------

def load_seed(experiment_name, seed, split_data, device='cpu'):

    config_path = Path(f'experiments/{experiment_name}/{experiment_name}_config.json')
    with config_path.open('r') as f:
        config = json.load(f) 

    set_seed(seed)
    
    data = build_dataloaders(train=split_data['train'],
                             val=split_data['val'],
                             test=split_data['test'],
                             batch_size=config['batch_size'],
                             seed=seed,
                             augment_train=config['augment_train'])
    
    feature_cols = data['feature_cols']
    
    model = build_model(config=config,
                        feature_cols=feature_cols)

    optimizer, scheduler, loss_fn = build_training_components(model=model,
                                                              config=config,
                                                              train_labels=split_data['train'][1])

    model_path = Path(f"experiments/{experiment_name}/seed_{seed}/checkpoint_best.pt")

    load_checkpoint(model=model,
                    model_path=model_path,
                    device=device,
                    optimizer=optimizer,
                    scheduler=scheduler)

    loaded_seed = {
        "model": model,
        "data": data,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "loss_fn": loss_fn
    }

    return loaded_seed