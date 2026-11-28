import os
import  torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models, transforms
from PIL import Image


# ==========================================================================================
# 1. Image Transforms
# ==========================================================================================
train_transforms = transforms.Compose([
    transforms.RandomCrop(32, padding = 4),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2, hue = 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])

eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])


# ==========================================================================================
# 2. DataSet
# ==========================================================================================
class CIFAR10Dataset(Dataset):
    def __init__(self, dataframe, image_dir, transform = None):
        self.df = dataframe.reset_index(drop = True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Retrieve image ID and class label
        image_id = self.df.loc[idx, 'id']
        label = self.df.loc[idx, 'label_idx']

        # Load image
        image_path = os.path.join(self.image_dir, f"{image_id}.png")
        image = Image.open(image_path).convert("RGB")

        # Apply data augmentations/preprocessing
        if self.transform:
            image = self.transform(image)

        return image, int(label)


# ==========================================================================================
# 3. ResNet-18 Architecture
# ==========================================================================================
def build_resnet18(num_classes = 10):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights = weights)

    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model