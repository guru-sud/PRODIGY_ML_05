import torch
import sys, os
sys.path.append(os.path.dirname(__file__))
from preprocess import get_dataloaders, FOOD_CLASSES, CALORIES
from model import get_model
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_, val_loader = get_dataloaders(DATA_DIR)
model = get_model(num_classes=11).to(DEVICE)
model.load_state_dict(torch.load(
    os.path.join(os.path.dirname(__file__), '..', 'saved_models', 'food_model.pth'),
    map_location=DEVICE))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds, target_names=FOOD_CLASSES))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=FOOD_CLASSES,
            yticklabels=FOOD_CLASSES, cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual'); plt.xlabel('Predicted')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), '..', 'confusion_matrix.png'))
plt.show()

print("\n--- Calorie Estimation per Class ---")
for cls in FOOD_CLASSES:
    print(f"{cls:20s}: {CALORIES[cls]} kcal per 100g")