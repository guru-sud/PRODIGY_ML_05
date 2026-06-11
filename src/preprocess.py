import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Food-11 classes with calorie info (per 100g)
FOOD_CLASSES = [
    'Bread', 'Dairy product', 'Dessert', 'Egg',
    'Fried food', 'Meat', 'Noodles-Pasta',
    'Rice', 'Seafood', 'Soup', 'Vegetable-Fruit'
]

CALORIES = {
    'Bread': 265,
    'Dairy product': 150,
    'Dessert': 350,
    'Egg': 155,
    'Fried food': 400,
    'Meat': 250,
    'Noodles-Pasta': 220,
    'Rice': 130,
    'Seafood': 120,
    'Soup': 50,
    'Vegetable-Fruit': 60
}

IMG_SIZE = 224

class FoodDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self._load_data()

    def _load_data(self):
        for label_idx, food_class in enumerate(FOOD_CLASSES):
            class_path = os.path.join(self.data_dir, food_class)
            if not os.path.exists(class_path):
                continue
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(class_path, img_file))
                    self.labels.append(label_idx)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform


def get_dataloaders(data_dir, batch_size=32):
    train_tf, val_tf = get_transforms()
    train_set = FoodDataset(os.path.join(data_dir, 'training'), transform=train_tf)
    val_set = FoodDataset(os.path.join(data_dir, 'validation'), transform=val_tf)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"Train: {len(train_set)} | Val: {len(val_set)}")
    return train_loader, val_loader