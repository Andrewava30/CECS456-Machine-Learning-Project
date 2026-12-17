# Setup

import os

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.manual_seed(0)
np.random.seed(0)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("PyTorch:", torch.__version__)
print("Using device:", device)

print(os.getcwd())


# Load Dataset

print("          --- Loading Dataset ---          ")
IMG_SIZE = (48,48)
BATCH_SIZE = 100

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # The images are grayscale, so we convert them to 1 channel just cause
    transforms.RandomHorizontalFlip(p=0.5),  # Randomly flip the images horizontally with a probability of 0.5
    transforms.RandomRotation(degrees=10),  # Randomly rotate the images by up to 10 degrees
    transforms.ToTensor()
])

full_train_set = datasets.ImageFolder(root="./dataset/train", transform=transform)
test_set = datasets.ImageFolder(root='dataset/test', transform=transform)


# Split the training set into training and validation sets
train_size = int(0.8 * len(full_train_set))
val_size = len(full_train_set) - train_size
train_set, val_set = torch.utils.data.random_split(full_train_set, [train_size, val_size])

class_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

print("train:", len(train_set), "  val:", len(val_set), "  test:", len(test_set))
image, label = train_set[0]
print("one image shape:", tuple(image.shape), "  dtype:", image.dtype)
print("pixel range: [{:.3f}, {:.3f}]".format(image.min().item(), image.max().item()))
print("label:", int(label), "->", class_names[label])

print("Categories:", class_names)
print("Number of Categories:", len(class_names))

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)


print("batches per epoch (train):", len(train_loader))

images, labels = next(iter(train_loader))
print("one batch of images:", tuple(images.shape))
print("one batch of labels:", tuple(labels.shape), labels.dtype, "  min:", labels.min().item(), "  max:", labels.max().item())


# Build Model

print("          --- Building Model ---          ")

model = nn.Sequential(
    # input: 1 x 48 x 48

    # Block 1
    nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    
    nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    
    nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    
    nn.Flatten(),
    nn.Linear(128 * 6 * 6, 256),
    nn.ReLU(),
    nn.Dropout(0.4),                               # helps reduce overfitting
    nn.Linear(256, 64),
    nn.ReLU(),
    nn.Dropout(0.4),                               # helps reduce overfitting
    nn.Linear(64, 7)  # 7 classes for facial emotions
).to(device)

print(model)

total_params = sum(p.numel() for p in model.parameters())
print("Total parameters:", total_params)

print("          --- TEST ---          ")
x = torch.zeros(1, 1, 48, 48, device=device)
print("input:".ljust(28), tuple(x.shape))
for i, layer in enumerate(model):
    x = layer(x)
    print(f"{i:2d} {layer.__class__.__name__:<20} {tuple(x.shape)}")

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001) # weight_decay is added to reduce overfitting


# Training Loop

print("          --- Training ---          ")

def run_epoch(model, loader, optimizer=None):
    # One pass over a DataLoader. Pass an optimizer to train; omit it to evaluate.
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, total_correct / total


EPOCHS = 20
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = run_epoch(model, train_loader, optimizer)
    val_loss, val_acc = run_epoch(model, val_loader)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(
        f"Epoch {epoch}/{EPOCHS}  "
        f"train loss {train_loss:.4f}  acc {train_acc:.4f}  "
        f"val loss {val_loss:.4f}  acc {val_acc:.4f}"
    )




# Evaluation


print("          --- Plot Model ---          ")
epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, history["train_loss"], marker="o", label="train")
plt.plot(epochs, history["val_loss"], marker="o", label="val")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, history["train_acc"], marker="o", label="train")
plt.plot(epochs, history["val_acc"], marker="o", label="val")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()


print("          --- Evaluate Model ---          ")

test_loss, test_acc = run_epoch(model, test_loader)
print("Total loss on Testing Set:", f"{test_loss:.4f}")
print("Accuracy of Testing Set:", f"{test_acc:.4f}")
