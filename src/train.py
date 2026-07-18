import os

import torch
import torch.nn as nn
import config
from data import get_dataloaders
from model import ResidualCNN

@torch.no_grad()
def evaluate(model, loader, loss_function, device):
    """Return ``(average_loss, accuracy)`` for ``model`` over ``loader``."""
    model.eval()

    total_loss = 0.0
    total_samples = 0
    correct = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = loss_function(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()

    return total_loss / total_samples, correct / total_samples


def train_one_epoch(model, loader, loss_function, optimizer, device):
    """Run a single training pass; return the average training loss."""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def main():
    torch.manual_seed(config.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        val_split=config.VAL_SPLIT,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED,
    )
    print(
        f"Train batches: {len(train_loader)} | "
        f"Val batches: {len(val_loader)} | "
        f"Test batches: {len(test_loader)}"
    )

    model = ResidualCNN().to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_FACTOR,
        patience=config.LR_PATIENCE,
        min_lr=config.MIN_LR,
    )

    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)

    best_val_accuracy = 0.0
    epochs_without_improvement = 0

    for epoch in range(config.EPOCHS):
        train_loss = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            device,
        )
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            loss_function,
            device,
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        torch.save(model.state_dict(), config.OUTPUT_PATH)

        if val_accuracy > best_val_accuracy + config.MIN_IMPROVEMENT:
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch + 1:3d}/{config.EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_accuracy:.4f} | "
            f"LR: {current_lr:.2e}"
        )
        print(f"Saved weights to {config.OUTPUT_PATH}")

        if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
            print(
                f"\nEarly stopping: no improvement for "
                f"{config.EARLY_STOPPING_PATIENCE} epochs."
            )
            break

    test_loss, test_accuracy = evaluate(model, test_loader, loss_function, device)
    print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
