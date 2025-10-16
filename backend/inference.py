import torch
from torchvision import transforms
from PIL import Image, ImageOps, ImageEnhance
from models.cnn import TrashClassifierCNN
import os
import json

# Path for class names file
CLASS_NAMES_FILE = "class_names.json"

# Default class labels (must match training order)
default_class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Create file only if it doesn't exist
if not os.path.exists(CLASS_NAMES_FILE):
    with open(CLASS_NAMES_FILE, "w") as f:
        json.dump(default_class_names, f)

# Load class names from file
with open(CLASS_NAMES_FILE, "r") as f:
    class_names = json.load(f)

# Enhanced transform pipeline
transform = transforms.Compose([
    transforms.Resize(150),                       # Resize shorter side to 150
    transforms.CenterCrop((128, 128)),            # Center crop for consistent focus
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

def preprocess_image(image_path):
    """Preprocess image for model prediction."""
    image = Image.open(image_path).convert("RGB")
    image = ImageOps.exif_transpose(image)
    image = ImageEnhance.Contrast(image).enhance(1.2)
    image = ImageEnhance.Sharpness(image).enhance(1.2)
    return transform(image).unsqueeze(0)

def predict_image(image_path, model_path="trash_classifier.pt"):
    """Run prediction on a given image."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_tensor = preprocess_image(image_path).to(device)

    model = TrashClassifierCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)

    return class_names[predicted.item()]

# Test script
if __name__ == "__main__":
    test_image = r"D:\projects\Trashnet-classifier\data\dataset-resized\cb.webp"
    if os.path.exists(test_image):
        pred = predict_image(test_image)
        print(f"Predicted class: {pred}")
    else:
        print("Image not found!")
