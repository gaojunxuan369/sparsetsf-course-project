"""Training and evaluation utilities shared by all experiment models."""

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Evaluation:
    """Metrics and resource information for one run."""

    mse: float
    mae: float
    train_seconds: float
    parameters: int


def fit_and_evaluate(
    model: nn.Module,
    train_set: Dataset,
    test_set: Dataset,
    val_set: Dataset,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    log_path: str | None = None,
    patience: int = 5,
    checkpoint_path: Path | None = None,
    lr_decay: float = 0.8,
    lr_warmup_epochs: int = 3,
) -> Evaluation:
    """Fit a model and evaluate it on the frozen test split."""
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, drop_last=True
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)
    started = time.perf_counter()
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "w", newline="", encoding="utf-8") if log_path else None
    log_writer = (
        csv.DictWriter(
            log_handle, fieldnames=["epoch", "learning_rate", "train_loss", "val_loss"]
        )
        if log_handle
        else None
    )
    if log_writer:
        log_writer.writeheader()
    model.train()
    best_loss = float("inf")
    best_state = None
    wait = 0
    for epoch in range(1, epochs + 1):
        # Match the SparseTSF paper and official implementation. Keep the
        # initial learning rate for the first three epochs, then decay by 0.8
        # after each subsequent epoch.
        scheduled_lr = (
            learning_rate
            if epoch <= lr_warmup_epochs
            else learning_rate * (lr_decay ** (epoch - lr_warmup_epochs))
        )
        for group in optimizer.param_groups:
            group["lr"] = scheduled_lr
        losses = []
        for inputs, targets in train_loader:
            predictions = model(inputs.to(device))
            loss = torch.mean((predictions - targets.to(device)) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for inputs, targets in val_loader:
                validation_losses.append(
                    float(
                        torch.mean(
                            (model(inputs.to(device)) - targets.to(device)) ** 2
                        ).item()
                    )
                )
        val_loss = sum(validation_losses) / len(validation_losses)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
        if log_writer:
            log_writer.writerow(
                {
                    "epoch": epoch,
                    "learning_rate": scheduled_lr,
                    "train_loss": sum(losses) / len(losses),
                    "val_loss": val_loss,
                }
            )
            log_handle.flush()
        if wait >= patience:
            break
        model.train()
    if log_handle:
        log_handle.close()
    if best_state is not None:
        model.load_state_dict(best_state)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, checkpoint_path)
    elapsed = time.perf_counter() - started
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            errors = model(inputs.to(device)) - targets.to(device)
            squared_error += errors.square().sum().item()
            absolute_error += errors.abs().sum().item()
            count += errors.numel()
    return Evaluation(
        mse=squared_error / count,
        mae=absolute_error / count,
        train_seconds=elapsed,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
    )
