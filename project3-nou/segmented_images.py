import os
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from sklearn.cluster import KMeans
from torchvision.utils import save_image

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

all_data = [("train", train_dataset), ("test", test_dataset)]

os.makedirs("segmented_data/train", exist_ok=True)
os.makedirs("segmented_data/test", exist_ok=True)

k = 18

for split_name, dataset in all_data:

    for idx, (image, label) in enumerate(dataset):
        image_np = image.permute(1, 2, 0).numpy()
        pixels = image_np.reshape(-1, 3)

        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(pixels)

        segmented = kmeans.cluster_centers_[kmeans.labels_]
        segmented = segmented.reshape(image_np.shape)

        segmented_tensor = torch.tensor(segmented).permute(2, 0, 1).float()

        save_path = f"segmented_data/{split_name}/img_{idx}.png"
        save_image(segmented_tensor, save_path)

    print(f"{split_name} done.")
