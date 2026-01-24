import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report
import torchvision
import torchvision.transforms as transforms

from cnn_model import SimpleCNN
from segmented_dataset import SegmentedDataset

batch_size = 32
epochs = 10
lr = 0.001
device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.ToTensor()

train_cifar = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
train_labels = [label for _, label in train_cifar]

test_cifar = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
test_labels = [label for _, label in test_cifar]

train_dataset = SegmentedDataset("segmented_data/train", labels=train_labels)
test_dataset  = SegmentedDataset("segmented_data/test",  labels=test_labels)

trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
testloader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = SimpleCNN().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


for epoch in range(epochs):
    model.train()
    train_preds = []
    train_labels_batch = []
    running_loss = 0.0

    for images, labels in trainloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        #calculare gradient
        loss.backward()

        #actualizare parametrii model
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        train_preds.extend(predicted.cpu().numpy())
        train_labels_batch.extend(labels.cpu().numpy())

    train_acc = accuracy_score(train_labels_batch, train_preds)
    print(f"\nEpoch [{epoch+1}/{epochs}]")
    print(f"Train Loss: {running_loss / len(trainloader):.4f}")
    print(f"Train Accuracy: {train_acc:.4f}")

model.eval()
test_preds = []
test_labels_batch = []

with torch.no_grad():  # dezactiveaza gradientele
    for images, labels in testloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        test_preds.extend(predicted.cpu().numpy())
        test_labels_batch.extend(labels.cpu().numpy())

test_acc = accuracy_score(test_labels_batch, test_preds)
print(f"\nTest Accuracy: {test_acc:.4f}")
print("\nClassification Report:")
print(classification_report(test_labels_batch, test_preds))
