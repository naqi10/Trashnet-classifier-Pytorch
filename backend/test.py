# test.py
import torch
from dataset import get_dataloaders
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from models.cnn import TrashClassifierCNN  # <-- replace with your actual model class

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test data
_, test_loader, class_names = get_dataloaders("data/dataset-resized")

model = TrashClassifierCNN()
# Load model
model = TrashClassifierCNN(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load(r"D:\projects\Trashnet-classifier\trash_classifier.pt", map_location=device))
model.eval()

# Testing
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Accuracy & Report
acc = accuracy_score(all_labels, all_preds)
print(f"Test Accuracy: {acc*100:.2f}%")
print(classification_report(all_labels, all_preds, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
