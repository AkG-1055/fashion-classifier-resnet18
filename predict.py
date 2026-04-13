import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

# Load checkpoint
checkpoint = torch.load("model/fashion_resnet18.pth", map_location="cpu")
class_names = checkpoint["class_names"]
num_classes = len(class_names)

# Rebuild model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Put your test image path here
image_path = "test_image.jpg"

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0)

with torch.no_grad():
    outputs = model(image)
    probabilities = torch.softmax(outputs, dim=1)
    top3_prob, top3_idx = torch.topk(probabilities, 3)

print("Top predictions:")
for i in range(3):
    idx = top3_idx[0][i].item()
    prob = top3_prob[0][i].item()
    print(f"{class_names[idx]}: {prob:.4f}")