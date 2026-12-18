import torch
from torch import nn
from torch.optim.lr_scheduler import (ReduceLROnPlateau, LinearLR, CosineAnnealingLR, SequentialLR)
from torch.optim import (Adam, AdamW)
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, accuracy_score

from pathlib import Path
import json

import random

import copy

from IPython.display import clear_output

#-------------------------------------------------------------------------------------------------------------------------------

from .models import (ROWNet, ResTCNClassifier, FocalLoss, load_checkpoint, train)

from .loading_data import class_weights, build_dataloaders

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Building Components -----------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def build_model(config:dict, feature_cols:list, device:str = 'cpu'):
    """
    Create and return the model specified in the configuration
        config: the configuration settings for the experiment 
        feature_cols: the names of the feature columns
        device: the device to put the model on

    Return: the model object specified in the configuration
    """

    # Build the ROWNet architecture
    if config['model'] == 'rownet':
        return ROWNet(
            feature_cols,
            hidden=config["hidden"],
            dropout=config["dropout"],
            block_dropout=config["block_dropout"]
        ).to(device)

    # Build the ResTCN architecture
    elif config['model'] == 'restcn':
        return ResTCNClassifier(input_shape=len(feature_cols) + 1,
                                hidden_units=config['hidden'],
                                output_shape=3,
                                dropout=config['dropout'],
                                block_dropout=config['block_dropout']).to(device)

    else:
        print('Model in config is not implemented')

#-------------------------------------------------------------------------------------------------------------------------------

def build_loss(config:dict, train_labels:list, device:str = 'cpu'):
    """
    Create and return the loss function specified in the configuration
            config: the configuration settings for the experiment
            train_labels: the list of training data labels 
            device: the device to use
    
    Return: the loss function object specified in the configuration
    """
    weights = class_weights(train_labels).to(device)

    loss_type = config["loss"]

    # Build weighted cross entropy loss with smoothing
    if loss_type == "weighted_ce":
        return nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=config['label_smoothing']
        )

    # Build cross entropy loss
    elif loss_type == "standard_ce":
        return nn.CrossEntropyLoss()

    # Build weighted cross entropy loss, no smoothing
    elif loss_type == "weighted_ce_no_smooth":
        return nn.CrossEntropyLoss(weight=weights)

    # Build focal loss 
    elif loss_type == "focal_loss":
        return FocalLoss(gamma=config['gamma'])

    # Build weighted focal loss
    elif loss_type == "weighted_focal":
        return FocalLoss(weight=weights, 
                         gamma=config['gamma'])

    else:
        raise ValueError(f"Unknown loss: {loss_type}")

#-------------------------------------------------------------------------------------------------------------------------------

def build_scheduler(optimizer, config:dict):
    """
    Create and return the scheduler specified in the configuration
            optimizer: the optimizer object being used
            config: the configuration settings for the experiment
    
    Return: the scheduler object specified in the configuration
    """

    # Buld Reduce on Plateau scheduler
    if config["scheduler"] == 'reduce_on_plateau':
        scheduler = ReduceLROnPlateau(
                optimizer,
                mode=config.get('plateau_mode', 'max'),
                factor=config.get('plateau_factor', 0.5),
                patience=config.get("plateau_patience", 8),
                min_lr=config.get("plateau_min_lr", 1e-5) 
            )

    # Build Cosine Annealing scheduler
    elif config["scheduler"] == 'cosine_annealing':
        warm = LinearLR(optimizer, start_factor=0.1, total_iters=5)
        cos = CosineAnnealingLR(optimizer, T_max=config["epochs"] - 5, eta_min=1e-6)
        scheduler = SequentialLR(optimizer, [warm, cos], milestones=[5])

    else:
        print("Scheduler not implemented")
        return None

    return scheduler

#-------------------------------------------------------------------------------------------------------------------------------

def build_optimizer(model, config:dict):
    """
        Create and return the optimizer specified in the configuration
                model: the model object being used
                config: the configuration settings for the experiment
        
                return: the optimizer object specified in the configuration
    """

    # Build AdamW optimizer
    if config['optimizer'] == 'AdamW':
        return AdamW(
                    model.parameters(),
                    lr=config["lr"],
                    weight_decay=config["weight_decay"]
                ) 

    # Build Adam optimizer
    elif config['optimizer'] == 'Adam':
        return Adam(
                    model.parameters(),
                    lr=config["lr"],
                    weight_decay=config["weight_decay"]
                ) 
    
    else:
        raise ValueError('OPTIMIZER HAS NOT BEEN IMPLEMENTED')

#-------------------------------------------------------------------------------------------------------------------------------

def build_training_components(model, config:dict, train_labels:list, device='cpu'):
    """
    Build and return the loss_function, optimizer, and scheduler specified in the config
        model: the model object being used
        config: the configuration settings for the experiment
        train_labels: the list of training data labels
        device: the device to use

    Return: tuple of (optimizer, scheduler, loss function)
    """

    # Build optimizer
    optimizer = build_optimizer(model, config)

    # Build scheduler, if specified in config
    if config["scheduler"]:
        scheduler = build_scheduler(optimizer, config)
    else:
        scheduler = None

    # Build loss function
    loss_fn = build_loss(config, train_labels, device=device)

    return optimizer, scheduler, loss_fn

#-------------------------------------------------------------------------------------------------------------------------------
#----------------------------- Running Experiments -----------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------------------------

def set_seed(seed:int) -> None:
    """
    Set all randomized modules to a seed for experiments
        seed: the seed used in the experiment
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

#-------------------------------------------------------------------------------------------------------------------------------

def evaluate_model(model, dataloader, device='cpu') -> dict:
    """
    Run the model on a dataloader and return the accuracy and F1 scores
        model: the model object being evaluated
        dataloader: the dataloader object to evaluate on
        device: the device to use

    Return: dictionary with keys 'accuracy' and 'macro_f1', holding the scores 
    """
    model.eval()

    predictions = []
    targets = []

    # Run the model and collect predictions
    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device)

            logits = model(X)
            preds = logits.argmax(dim=1)

            predictions.extend(preds.cpu().numpy())
            targets.extend(y.numpy())

    # Calculate the accuracy and f1 score
    scores = {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    }

    return scores

#-------------------------------------------------------------------------------------------------------------------------------

def run_experiment(config:dict, seed:int, experiment_name:str, split_data:dict, device:str = 'cpu', skip_existing_exp:bool = True) -> dict:
    """
    Prepare and run the experiment outlined in the configuration, saving the results
        config: the configuration for the experiment
        seed: the seed to use
        experiment_name: the name of the experiment (ie. hidden_unit_64)
        split_data: dictionary holding the (tables, labels, names) for train and val sets
        device: the device to run on
        skip_existing_exp: if set to true, skip training runs that have the same experiment + seed as an existing saved experiment

    Return: dictionary containing the config, experiment_name, seed, val acc/f1, total epochs, best epoch, and training time
    """

    # Set seed for experiment
    set_seed(seed)

    # Create the output directory for the results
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
    model = build_model(config=config, 
                        feature_cols=data["feature_cols"], 
                        device=device)
    optimizer, scheduler, loss_fn = build_training_components(
                                                                model,
                                                                config,
                                                                split_data["train"][1]
                                                            )

    # Paths for the model and result file
    checkpoint_path = run_dir / "checkpoint.pt"
    result_json = run_dir / f'{run_dir.name}.json'

    # If skipping existing experiment seeds, collect the seed's existing data to use in evaluating overall performance 
    if skip_existing_exp and result_json.is_file():
        print(f'SKIPPED TRAINING: {experiment_name} seed {seed}')
        with result_json.open('r') as f:
            history = json.load(f)

    # Train the model and record the training/validation history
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

    # Evaluate the best checkpoint on validation data
    metrics = evaluate_model(model=model, dataloader=val_loader, device=device)

    # Clear the notebook display of training progress to make room for next experiment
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

def run_sweep(baseline:dict, experiments:dict, split_data:dict, seeds=(11, 22, 33), device:str = 'cpu', skip_existing_exp:bool = True) -> pd.DataFrame:
    """
    Run a full sweep of experiments, performing each trial on multiple seeds 
        baseline: the baseline configuration dictionary
        experiments: dictionary of experiments with names and details of what parameters to change
        split_data: dictionary holding the (tables, labels, names) for train and val sets
        seeds: the set of seeds to run each experiment on
        device: the device to run on
        skip_existing_exp: if set to true, skip training for runs that have the same experiment + seed as an existing saved experiment

    Return: Dataframe containing the evaluation results for each experimental run on each seed
    """
    results = []

    # Loop through each experiment, overidding the baseline configuration file with the experimental changes
    for experiment_name, overrides in experiments.items():
        config = {**baseline, **overrides}

        f1_scores = []
        epochs = []
        current_mean_f1 = 0
        current_mean_epochs = 0

        # Run each experiment on every seed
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

        # Save the experiment's configuration in the experiment directory as a json file
        config_path = Path(f'experiments/{experiment_name}/{experiment_name}_config.json')
        with config_path.open('w') as f:
            json.dump(config, f, indent=2)


    return pd.DataFrame(results)

#-------------------------------------------------------------------------------------------------------------------------------

def summarize_results(results:pd.DataFrame):
    """
    Summarize each experiment's results across all seeds
        results: the results dataframe as returned by 'run_sweep'

    Return: Experiment results with each metric aggregated across seeds 
    """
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

def rank_seeds(experiment_name:str, experiment_folder:Path = None) -> list:
    """"
    Look through an experiment's seed histories and rank their performance
        experiment_name: the experiment's name
        experiment_folder: the folder containing each seed's results for that experiment

    return: List of seeds and their val f1, sorted by the val f1 score
    """
    if experiment_folder is None:
        experiment_folder = Path(f'experiments/{experiment_name}')

    seeds = []
    for seed in experiment_folder.iterdir():
        if not seed.is_dir():
            continue

        result_path = seed / f'{seed.name}.json'
        with result_path.open('r') as f:
            seed_results = json.load(f)

        best_val_f1 = max(seed_results['val_f1'])

        seeds.append((seed.stem, best_val_f1))

    seeds.sort(key=lambda seed: seed[1], reverse=True)

    return seeds

#-------------------------------------------------------------------------------------------------------------------------------

def load_seed(experiment_name, seed, feature_cols, split_data=None, device='cpu') -> dict:
    """
    Load a specific seed's model, data, and training components based on the experiment's configuration file
        experiment_name: the experiment's name
        seed: the seed to load
        feature_cols: the list of feature columns
        split_data: the data used when training (required to build components)
        device: the device to use

    Return: dictionary with model, data, and training components
    """

    config_path = Path(f'experiments/{experiment_name}/{experiment_name}_config.json')
    with config_path.open('r') as f:
        config = json.load(f) 

    set_seed(seed)

    model = build_model(config=config,
                            feature_cols=feature_cols)
    
    if split_data:
        data = build_dataloaders(train=split_data['train'],
                                val=split_data['val'],
                                test=split_data['test'],
                                batch_size=config['batch_size'],
                                seed=seed,
                                augment_train=config['augment_train'])    


        optimizer, scheduler, loss_fn = build_training_components(model=model,
                                                                config=config,
                                                                train_labels=split_data['train'][1])

    else:
        data, optimizer, scheduler, loss_fn = None, None, None, None

    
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