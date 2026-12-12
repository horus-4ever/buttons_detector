import random
from pathlib import Path
import time
from typing import Dict

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from model.prtr import build_model
from model.criterion import HungarianMatcher, SetCriterion
from model.config import ModelConfig
from model.utils import load_weights, freeze_backbone
from dataformat.dataset import DatasetConfig
from .transforms import TrainingTransform, ValidationTransform
from .commons import collate_fn
from .evaluator import get_evaluator
from .trainer import Trainer
from commons.repository import branch_infos


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)


def format_stats(stats: Dict[str, float]):
    """
    Format the loss statistics to display to the user.
    """
    parts = [
        f"Loss={stats.get('loss', 0.0):.2f}",
        f"CE={stats.get('ce_loss', 0.0):.2f}",
        f"L1={stats.get('L1_loss_pair', 0.0):.2f}",
        f"IoU={stats.get('GIoU_loss_pair', 0.0):.2f}"
    ]
    return "(" + ", ".join(parts) + ")"


def init_trainer(model_config: ModelConfig):
    parameters = model_config.training_parameters
    # get the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    # set the random seed
    random.seed(parameters.seed)
    torch.manual_seed(parameters.seed)
    # get the dataset
    dataset_config = DatasetConfig.open(parameters.dataset)
    dataset_config.load() # builds cache
    train_dataset, val_dataset, test_dataset = dataset_config.to_torch_dataset()
    image_size = parameters.img_size
    train_dataset.transform = TrainingTransform(model_config.augmentations, image_size)
    val_dataset.transform = ValidationTransform(image_size)
    test_dataset.transform = ValidationTransform(image_size)

    # create the data loaders
    # all the loaders are initialized with the same random seed
    loader_generator = torch.Generator()
    loader_generator.manual_seed(parameters.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=parameters.batch_size,
        shuffle=True,
        num_workers=parameters.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=parameters.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=parameters.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
    )
    # build the model
    model = build_model(model_config)
    model = model.to(device)
    print(f"# model built and loaded to '{device}'")
    # if finetuning, then load the weights
    if parameters.finetune is not None:
        load_weights(model, parameters.finetune, device)
        freeze_backbone(model)

    # display statistics over the number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    total_params_backbone = sum(p.numel() for p in model.backbone.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("# Number of parameters:", total_params)
    print("# Number of parameters of the backbone:", total_params_backbone)
    print("# Trainable parameters:", trainable_params)
    # display statistics over the number of images in the dataset
    train_dataset_length = len(train_dataset)
    validation_dataset_length = len(val_dataset)
    test_dataset_length = len(test_dataset)
    total_dataset_length = train_dataset_length + validation_dataset_length + test_dataset_length
    train_ratio = train_dataset_length / total_dataset_length
    val_ratio = validation_dataset_length / total_dataset_length
    test_ratio = test_dataset_length / total_dataset_length
    print(f"$ train={train_dataset_length}, validation={validation_dataset_length}, test={test_dataset_length}")
    print(f"$   --> {train_ratio:.2f}/{val_ratio:.2f}/{test_ratio:.2f}")

    matcher = HungarianMatcher(
        cost_class=parameters.cost_class,
        cost_coord=parameters.cost_coord,
        cost_giou=parameters.cost_giou
    )

    criterion = SetCriterion(
        num_classes=1,
        matcher=matcher,
        weight_dict={
            "cost_ce": parameters.cost_class,
            "cost_l1": parameters.cost_coord,
            "cost_giou": parameters.cost_giou
        },
        eos_coef=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=parameters.lr,
        weight_decay=parameters.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=30, # NOTE: ABLATION longer for real only, step size of 30 instead of 20
        gamma=0.1,
    )

    evaluator = get_evaluator(threshold=0.9)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        dataloader=train_loader,
        val_dataloader=val_loader,
        test_dataloader=test_loader,
        model_config=model_config,
        dataset_config=dataset_config,
        evaluator=evaluator,
        branch_infos=branch_infos()
    )
    return trainer


def train(model_config: ModelConfig, resume_path=None, save_weights_folder="checkpoints"):
    save_dir = Path(save_weights_folder)
    save_dir.mkdir(parents=True, exist_ok=True)

    trainer = init_trainer(model_config)

    save_directory = save_dir / model_config.name
    if save_directory.exists() and list(save_directory.glob("*")):
        answer = input(f"The directory '{save_directory}' already exists. Continue [y/n]: ")
        if answer.lower() not in ("y", "yes"):
            exit(-1)
        answer = input("Are you sure? [y/n]: ")
        if answer.lower() not in ("y", "yes"):
            exit(-1)
    save_directory.mkdir(parents=True, exist_ok=True)
    history_model_path = save_directory / f"{model_config.name}_history.pt"
    best_model_path = save_directory / f"{model_config.name}.pt"

    num_epochs = model_config.training_parameters.num_epochs
    start_epoch = trainer.epoch
    # training loop
    for epoch in range(start_epoch, start_epoch + num_epochs):
        print(f"\033[1;34mEPOCH [{epoch + 1:<3} / {start_epoch + num_epochs}]\033[0m")
        # step one epoch of the trainer
        start_time = time.time_ns()
        train_stats, val_stats, val_evaluation, test_evaluation = trainer.step()
        elapsed = (time.time_ns() - start_time) / 1e9
        # display the epoch results
        print(
            "\033[1m"
            "  - STATS: "
            f"train {format_stats(train_stats)} | "
            f"val {format_stats(val_stats)}"
            f"\n  - TIME: {elapsed:.4f}s"
            "\033[0m"
        )
        # save the last model, and the best one
        trainer.save_checkpoint(history_model_path)
        if trainer.last_was_best:
            trainer.save_checkpoint(best_model_path)
            print(f"  🟢 New best model saved (loss={val_stats['loss']:.4f})")
        else:
            print("  🟡 No new best model")

