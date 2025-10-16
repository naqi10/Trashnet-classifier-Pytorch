from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import io
from models.cnn import TrashClassifierCNN  # Your model class
import json

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = TrashClassifierCNN(num_classes=len(class_names))
model.load_state_dict(torch.load("trash_classifier.pt", map_location=device))
model.to(device)
model.eval()

# Image transforms (same as training)
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

# FastAPI app
app = FastAPI()

origins = [
    "http://localhost:3000",  # React dev server
    "http://127.0.0.1:3000"   # Sometimes React runs here
]

# Allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        class_name = class_names[predicted.item()]

    return {"prediction": class_name}
