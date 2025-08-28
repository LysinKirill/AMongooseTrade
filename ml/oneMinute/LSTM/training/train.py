import torch
import numpy as np
from logging import Logger
from torch.utils.data import DataLoader
from ml.oneMinute.LSTM.training.evaluate import evaluate_model
from ml.dataAugmentation.Normalizer import Normalizer
from ml.oneMinute.LSTM.configuration.TrainingConfiguration import TrainingConfiguration


#TODO: definitely a bad abstraction. Should either be inlined in training pipeline or conform to a more general explicit interface
def train_model(
    model: torch.nn.Module,
    training_configuration: TrainingConfiguration,
    train_loader: DataLoader,
    test_loader: DataLoader,
    scaler: Normalizer,
    device: str, #TODO: use enum
    logger: Logger,
    optimizer, #TODO: no typing
    criterion = torch.nn.MSELoss() #TODO: attempt to add typing with torch _Loss leads to access to protected member. Maybe use own type abstraction?
) -> None:
    for epoch in range(training_configuration.epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            predictions = model(xb)
            loss = criterion(predictions, yb)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        avg_loss = np.mean(train_losses)
        logger.debug(f"Epoch {epoch + 1}/{training_configuration.epochs} --> Train Loss: {avg_loss:.6f}")

        val_metrics = evaluate_model(model, test_loader, scaler, criterion, device)

        logger.debug(f"\nEpoch {epoch + 1}/{training_configuration.epochs}")
        logger.debug(f"Train Loss: {np.mean(train_losses):.6f}")
        logger.debug("Validation Metrics:")
        logger.debug(f"- Loss: {val_metrics['test_loss']:.6f}")
        logger.debug(f"- MAE: ${val_metrics['mae']:.4f}")
        logger.debug(f"- RMSE: ${val_metrics['rmse']:.4f}")
        logger.debug(f"- R²: {val_metrics['r2']:.6f}")
        logger.debug(f"- Direction Accuracy: {val_metrics['direction_accuracy']:.2%}")
