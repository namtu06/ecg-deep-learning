import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader

from pathlib import Path
import random
import time
import copy

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print("PyTorch version:", torch.__version__)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    

DATA_DIR = Path(".")
CHECKPOINT_DIR = Path("notebooks/checkpoints")
RESULTS_DIR = Path("results")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)



DATA_PATH = DATA_DIR / "ecg_dataset.npz"

print("Dataset path:", DATA_PATH)
print("Checkpoint directory:", CHECKPOINT_DIR)
print("Results directory:", RESULTS_DIR)

# Dataset configs

NUM_CLASSES = 5
CLASS_NAMES = ["N", "S", "V", "F", "Q"]

INPUT_CHANNELS = 1
INPUT_LENGTH = 252

# Winning architecture
BASE_CHANNELS = 32
N_BLOCKS = 16
STRIDE = 2
DROPOUT_RATE = 0.2
NORM_TYPE = "batch"

# Winning training configuration
BATCH_SIZE = 128
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 20

print("Experiment configuration initialized.")

experiment_results = []

def record_experiment(
    experiment_name,
    configuration,
    best_epoch,
    best_val_loss,
    best_val_accuracy,
    best_val_f1,
    trainable_parameters,
    training_time
):
    experiment_results.append({
        "experiment": experiment_name,
        "configuration": configuration,
        "best_epoch": best_epoch,
        "val_loss": best_val_loss,
        "val_accuracy": best_val_accuracy,
        "val_macro_f1": best_val_f1,
        "parameters": trainable_parameters,
        "training_time_seconds": training_time
    })

results_df = pd.DataFrame(experiment_results)

print("Experiment tracking initialized.")

dataset = np.load(DATA_PATH)

X_train = dataset["X_train"].astype(np.float32)
y_train = dataset["y_train"]

X_val = dataset["X_val"].astype(np.float32)
y_val = dataset["y_val"]

X_test = dataset["X_test"].astype(np.float32)
y_test = dataset["y_test"]

rr_train = dataset["rr_train"].astype(np.float32)
rr_val = dataset["rr_val"].astype(np.float32)
rr_test = dataset["rr_test"].astype(np.float32)

# Convert string labels to integer indices if necessary
class_to_idx = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}

if y_train.dtype.kind in {"U", "S", "O"}:
    y_train = np.array([class_to_idx[label] for label in y_train])

if y_val.dtype.kind in {"U", "S", "O"}:
    y_val = np.array([class_to_idx[label] for label in y_val])

if y_test.dtype.kind in {"U", "S", "O"}:
    y_test = np.array([class_to_idx[label] for label in y_test])

y_train = y_train.astype(np.int64)
y_val = y_val.astype(np.int64)
y_test = y_test.astype(np.int64)

# Add channel dimension if necessary
if X_train.ndim == 2:
    X_train = X_train[:, np.newaxis, :]
    X_val = X_val[:, np.newaxis, :]
    X_test = X_test[:, np.newaxis, :]

print("MIT-BIH dataset loaded.")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nRR features:")
print("Train:", rr_train.shape)
print("Validation:", rr_val.shape)
print("Test:", rr_test.shape)

rr_mean = rr_train.mean(axis=0)
rr_std = rr_train.std(axis=0)

rr_std[rr_std == 0] = 1.0

rr_train_norm = ((rr_train - rr_mean) / rr_std).astype(np.float32)
rr_val_norm = ((rr_val - rr_mean) / rr_std).astype(np.float32)
rr_test_norm = ((rr_test - rr_mean) / rr_std).astype(np.float32)

print("RR normalization complete.")
print("Training means:", rr_train_norm.mean(axis=0))
print("Training standard deviations:", rr_train_norm.std(axis=0))

class ECGDatasetWithRR(Dataset):
    def __init__(self, X, rr, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.rr = torch.tensor(rr, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.rr[idx], self.y[idx]


train_dataset = ECGDatasetWithRR(
    X_train, rr_train_norm, y_train
)

val_dataset = ECGDatasetWithRR(
    X_val, rr_val_norm, y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_dataset = ECGDatasetWithRR(
    X_test, rr_test_norm, y_test
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))


def get_norm(norm_type, channels):
    if norm_type == "batch":
        return nn.BatchNorm1d(channels)

    elif norm_type == "group":
        return nn.GroupNorm(num_groups=8, num_channels=channels)

    elif norm_type == "layer":
        return nn.GroupNorm(num_groups=1, num_channels=channels)

    else:
        raise ValueError(f"Unknown normalization type: {norm_type}")


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        norm_type="batch"
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1,
            bias=False
        )
        self.norm1 = get_norm(norm_type, out_channels)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1,
            bias=False
        )
        self.norm2 = get_norm(norm_type, out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride,
                    bias=False
                ),
                get_norm(norm_type, out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.norm1(out)
        out = torch.relu(out)

        out = self.conv2(out)
        out = self.norm2(out)

        out += identity
        out = torch.relu(out)

        return out

class Resnet1DWithRRCapped(nn.Module):
    def __init__(
        self,
        in_channels=1,
        stride=2,
        n_blocks=8,
        norm_type="batch",
        dropout_rate=0.0,
        verbose=False
    ):
        super().__init__()

        self.verbose = verbose
        self.n_blocks = n_blocks
        self.dropout_rate = dropout_rate

        # ECG waveform branch
        self.out_channels_list = [
            min(32 * (i + 1), 256)
            for i in range(n_blocks)
        ]

        layers = []
        current_channels = in_channels

        for i, out_channels in enumerate(self.out_channels_list):
            current_stride = stride if i > 0 else 1

            layers.append(
                ResidualBlock(
                    current_channels,
                    out_channels,
                    stride=current_stride,
                    norm_type=norm_type
                )
            )

            current_channels = out_channels

        self.blocks = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # RR feature branch
        self.rr_branch = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )

        # Classification head
        self.dropout = nn.Dropout(p=dropout_rate)

        self.linear = nn.Linear(
            self.out_channels_list[-1] + 16,
            5
        )

    def forward(self, x, rr):
        for i, block in enumerate(self.blocks):
            x = block(x)

            if self.verbose:
                print(f"Block {i + 1}: output shape = {x.shape}")

        x = self.global_pool(x)
        x = torch.flatten(x, start_dim=1)

        rr = self.rr_branch(rr)

        combined = torch.cat((x, rr), dim=1)

        combined = self.dropout(combined)

        return self.linear(combined)
    
    
def train_one_epoch_rr(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    all_predictions = []
    all_targets = []

    for X_batch, rr_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        rr_batch = rr_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch, rr_batch)
        loss = criterion(logits, y_batch)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_targets.extend(y_batch.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_targets, all_predictions
    )

    epoch_f1 = f1_score(
        all_targets, all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


def evaluate_rr(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    all_predictions = []
    all_targets = []

    with torch.inference_mode():
        for X_batch, rr_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            rr_batch = rr_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch, rr_batch)
            loss = criterion(logits, y_batch)

            running_loss += loss.item() * X_batch.size(0)

            predictions = torch.argmax(logits, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_targets, all_predictions
    )

    epoch_f1 = f1_score(
        all_targets, all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1

experiment_results = []

# ============================================================
# FINAL MODEL TRAINING
# ============================================================

print("\nInitializing final RR-enhanced ResNet...")

model = Resnet1DWithRRCapped(
    in_channels=INPUT_CHANNELS,
    stride=STRIDE,
    n_blocks=N_BLOCKS,
    norm_type=NORM_TYPE,
    dropout_rate=DROPOUT_RATE,
    verbose=False
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print("Trainable parameters:", sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
))

# ============================================================
# TRAINING LOOP
# ============================================================

best_val_f1 = -1.0
best_epoch = 0
best_model_state = None

training_history = []

training_start = time.time()

for epoch in range(1, EPOCHS + 1):

    train_loss, train_accuracy, train_f1 = train_one_epoch_rr(
        model,
        train_loader,
        criterion,
        optimizer,
        DEVICE
    )

    val_loss, val_accuracy, val_f1 = evaluate_rr(
        model,
        val_loader,
        criterion,
        DEVICE
    )

    training_history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_f1
    })

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train F1: {train_f1:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch = epoch
        best_model_state = copy.deepcopy(model.state_dict())

training_time = time.time() - training_start

# Restore best validation checkpoint
model.load_state_dict(best_model_state)

print("\nTraining completed.")
print("Best epoch:", best_epoch)
print("Best validation macro-F1:", best_val_f1)
print(f"Total training time: {training_time:.2f} seconds")

# ============================================================
# TRAINING AND VALIDATION LOSS VISUALIZATION
# ============================================================

history_df = pd.DataFrame(training_history)

plt.figure(figsize=(10, 5))

plt.plot(
    history_df["epoch"],
    history_df["train_loss"],
    label="Training Loss",
    marker="o"
)

plt.plot(
    history_df["epoch"],
    history_df["val_loss"],
    label="Validation Loss",
    marker="o"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label=f"Best Epoch ({best_epoch})"
)

plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training and Validation Loss")
plt.xticks(history_df["epoch"])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# MIT-BIH TEST EVALUATION
# ============================================================

test_loss, test_accuracy, test_f1 = evaluate_rr(
    model,
    test_loader,
    criterion,
    DEVICE
)

print("\nMIT-BIH TEST RESULTS")
print("====================")
print(f"Test loss:     {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Test macro-F1: {test_f1:.4f}")

# ============================================================
# SAVE FINAL MODEL
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_f1,
        "training_history": training_history,
        "config": {
            "n_blocks": N_BLOCKS,
            "stride": STRIDE,
            "norm_type": NORM_TYPE,
            "dropout_rate": DROPOUT_RATE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS
        },
        "rr_mean": rr_mean,
        "rr_std": rr_std
    },
    CHECKPOINT_DIR / "final_rr_resnet.pth"
)

pd.DataFrame(training_history).to_csv(
    RESULTS_DIR / "final_training_history.csv",
    index=False
)

print("\nFinal model and training history saved.")