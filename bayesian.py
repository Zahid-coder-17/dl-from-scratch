
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import optuna
import random
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------
# Device
# -------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# -------------------------------------------------
# Dataset
# -------------------------------------------------
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128)

# -------------------------------------------------
# Model
# -------------------------------------------------
class Net(nn.Module):

    def __init__(self, hidden_size, dropout_rate):

        super(Net, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(28 * 28, hidden_size),
            nn.ReLU(),

            nn.Dropout(dropout_rate),

            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),

            nn.Dropout(dropout_rate),

            nn.Linear(hidden_size, 10)
        )

    def forward(self, x):

        x = x.view(x.size(0), -1)

        return self.network(x)

# -------------------------------------------------
# Training Function
# -------------------------------------------------
def train_model(model, optimizer, criterion, epochs=5):

    model.train()

    for epoch in range(epochs):

        running_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

# -------------------------------------------------
# Evaluation Function
# -------------------------------------------------
def evaluate_model(model):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    return accuracy

# -------------------------------------------------
# Optuna Objective Function
# -------------------------------------------------
def objective(trial):

    # Hyperparameters
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)

    hidden_size = trial.suggest_categorical(
        "hidden_size",
        [32, 64, 128, 256]
    )

    dropout_rate = trial.suggest_float(
        "dropout_rate",
        0.1,
        0.5
    )

    # Model
    model = Net(
        hidden_size=hidden_size,
        dropout_rate=dropout_rate
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr
    )

    criterion = nn.CrossEntropyLoss()

    # Train
    train_model(
        model,
        optimizer,
        criterion,
        epochs=5
    )

    # Evaluate
    accuracy = evaluate_model(model)

    return accuracy

# -------------------------------------------------
# Run Optuna Study
# -------------------------------------------------
study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=50
)

# -------------------------------------------------
# Best Optuna Result
# -------------------------------------------------
print("\n" + "="*60)
print("BEST OPTUNA CONFIGURATION")

print("Best Accuracy:", study.best_value)

print("Best Params:")
print(study.best_params)

# -------------------------------------------------
# Random Search
# -------------------------------------------------
print("\n" + "="*60)
print("RUNNING RANDOM SEARCH")

random_results = []

for trial in range(50):

    config = {
        "lr": 10 ** random.uniform(-4, -1),
        "hidden_size": random.choice([32, 64, 128, 256]),
        "dropout_rate": random.uniform(0.1, 0.5)
    }

    model = Net(
        hidden_size=config["hidden_size"],
        dropout_rate=config["dropout_rate"]
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"]
    )

    criterion = nn.CrossEntropyLoss()

    train_model(
        model,
        optimizer,
        criterion,
        epochs=5
    )

    accuracy = evaluate_model(model)

    config["accuracy"] = accuracy

    random_results.append(config)

    print(f"Trial {trial+1} Accuracy: {accuracy:.2f}%")

# -------------------------------------------------
# Random Search Best
# -------------------------------------------------
random_df = pd.DataFrame(random_results)

best_random = random_df.sort_values(
    by="accuracy",
    ascending=False
).iloc[0]

print("\n" + "="*60)
print("BEST RANDOM SEARCH CONFIG")

print(best_random)

# -------------------------------------------------
# Optimization History Plot
# -------------------------------------------------
optuna_accuracies = [
    t.value for t in study.trials
]

random_accuracies = random_df["accuracy"].tolist()

best_optuna_so_far = []
best_random_so_far = []

current_best = 0

for acc in optuna_accuracies:

    current_best = max(current_best, acc)

    best_optuna_so_far.append(current_best)

current_best = 0

for acc in random_accuracies:

    current_best = max(current_best, acc)

    best_random_so_far.append(current_best)

# -------------------------------------------------
# Plot
# -------------------------------------------------
plt.figure(figsize=(10, 6))

plt.plot(
    best_optuna_so_far,
    label="Optuna Bayesian Optimization"
)

plt.plot(
    best_random_so_far,
    label="Random Search"
)

plt.xlabel("Trial")

plt.ylabel("Best Accuracy So Far")

plt.title("Bayesian Optimization vs Random Search")

plt.legend()

plt.grid(True)

plt.show()

# -------------------------------------------------
# Final Comparison
# -------------------------------------------------
print("\n" + "="*60)
print("FINAL COMPARISON")

print(f"Best Optuna Accuracy : {max(optuna_accuracies):.2f}%")

print(f"Best Random Accuracy : {max(random_accuracies):.2f}%")