import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

# Labels from the ChestX-ray14 dataset
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia", "No Finding"
] 

# Image preprocessing — must match what VGG16 expects
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_model():
    # Load VGG16 with pretrained ImageNet weights as a starting point
    model = models.vgg16(weights='IMAGENET1K_V1')
    # Replace the last layer to output 15 classes (our chest conditions)
    model.classifier[6] = nn.Linear(4096, len(LABELS))
    model.eval()
    return model

def predict(image_bytes, model):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = transform(image).unsqueeze(0)  # add batch dimension
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.sigmoid(output)[0]  # multi-label, so sigmoid not softmax
    
    # Get top 3 findings
    top3_idx = probabilities.topk(3).indices.tolist()
    results = []
    for idx in top3_idx:
        results.append({
            "condition": LABELS[idx],
            "confidence": round(float(probabilities[idx]) * 100, 1)
        })
    return results