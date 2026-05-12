import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import random
import pandas as pd

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# -----------------------------
# Dataset
# -----------------------------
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

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# -----------------------------
# Search Space
# -----------------------------
search_space = {
    "depth": [1, 2, 3, 4],
    "width": [32, 64, 128, 256],
    "activation": ["relu", "tanh", "sigmoid"],
    "lr": [0.1, 0.01, 0.001]
}

# -----------------------------
# Activation Selector
# -----------------------------
def get_activation(name):
    if name == "relu":
        return nn.ReLU()
    elif name == "tanh":
        return nn.Tanh()
    elif name == "sigmoid":
        return nn.Sigmoid()

# -----------------------------
# Dynamic Neural Network
# -----------------------------
class DynamicNet(nn.Module):
    def __init__(self, input_size, depth, width, activation):
        super(DynamicNet, self).__init__()

        layers = []

        layers.append(nn.Linear(input_size, width))
        layers.append(get_activation(activation))

        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(get_activation(activation))

        layers.append(nn.Linear(width, 10))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.network(x)

# -----------------------------
# Train Function
# -----------------------------
def train_model(model, optimizer, criterion, epochs=10):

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

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss:.4f}")

# -----------------------------
# Evaluation Function
# -----------------------------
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

# -----------------------------
# Random Search
# -----------------------------
results = []

NUM_TRIALS = 20

for trial in range(NUM_TRIALS):

    # Random configuration
    config = {
        "depth": random.choice(search_space["depth"]),
        "width": random.choice(search_space["width"]),
        "activation": random.choice(search_space["activation"]),
        "lr": random.choice(search_space["lr"])
    }

    print("\n" + "="*60)
    print(f"TRIAL {trial+1}")
    print("Config:", config)

    # Build model
    model = DynamicNet(
        input_size=28*28,
        depth=config["depth"],
        width=config["width"],
        activation=config["activation"]
    ).to(device)

    # Loss + Optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"]
    )

    # Train
    train_model(model, optimizer, criterion, epochs=10)

    # Evaluate
    accuracy = evaluate_model(model)

    print(f"Validation Accuracy: {accuracy:.2f}%")

    # Store result
    config["accuracy"] = accuracy

    results.append(config)

# -----------------------------
# Ranking Results
# -----------------------------
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="accuracy",
    ascending=False
)

print("\n" + "="*60)
print("TOP CONFIGURATIONS")
print(results_df)

# -----------------------------
# Best Configuration
# -----------------------------
best_config = results_df.iloc[0]

print("\nBEST CONFIGURATION")
print(best_config)