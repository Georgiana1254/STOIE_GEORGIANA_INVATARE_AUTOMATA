import os
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image  # ca să citești imaginile

class SegmentedDataset(Dataset):
    def __init__(self, folder, labels, transform=None):
        self.folder = folder
        self.labels = labels
        self.files = sorted(os.listdir(folder))
        self.transform = transform

        assert len(self.files) == len(self.labels)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.folder, self.files[idx])
        image = read_image(file_path).float() / 255.0  

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label
