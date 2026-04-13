import streamlit as st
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

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

st.set_page_config(page_title="Fashion Classifier V2")
st.title("Fashion Classifier V2")
st.write("Upload an RGB fashion image for prediction.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top3_prob, top3_idx = torch.topk(probabilities, 3)

    st.subheader("Top Predictions")
    for i in range(3):
        idx = top3_idx[0][i].item()
        prob = top3_prob[0][i].item()
        st.write(f"{class_names[idx]}: {prob:.4f}")