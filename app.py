import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# --- MODEL DEFINITION ---
class ImageModel(nn.Module):
    def __init__(self):
        super(ImageModel, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 16, 5, padding=1), nn.ReLU(), nn.MaxPool2d(4, 2),
            nn.Conv2d(16, 16, 5, padding=1), nn.ReLU(), nn.MaxPool2d(4, 2),
            nn.Conv2d(16, 32, 5, padding=1), nn.ReLU(), nn.MaxPool2d(4, 2),
            nn.Conv2d(32, 64, 5, padding=1), nn.ReLU(),
        )
        self.maxpool = nn.MaxPool2d(4, 2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(6400, 2048), nn.ReLU(),
            nn.Linear(2048, 3)
        )
        self.gradient = None

    def activations_hook(self, grad):
        self.gradient = grad

    def forward(self, x):
        x = self.feature_extractor(x)
        if self.gradient is not None:
            # Remove any previous hook to avoid accumulation
            pass  # (hooks are removed automatically after backward, but safe)
        x.register_hook(self.activations_hook)
        x = self.maxpool(x)
        x = self.classifier(x)
        return x

    def get_activation_gradients(self):
        return self.gradient

    def get_activation(self, x):
        return self.feature_extractor(x).detach()  # detach to save memory


# --- Grad-CAM Function ---
def get_gradcam(model, image_tensor, target_class_idx):
    model.gradient = None  # Reset gradients
    model.zero_grad()

    logits = model(image_tensor)
    pred_score = logits[0, target_class_idx]
    pred_score.backward()

    gradients = model.get_activation_gradients()  # [1, 64, H, W]
    if gradients is None:
        raise ValueError("Gradients not captured – check hook registration.")

    pooled_gradients = torch.mean(gradients, dim=(0, 2, 3))  # [64]

    activations = model.get_activation(image_tensor)  # [1, 64, H, W]

    for i in range(activations.shape[1]):
        activations[:, i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activations, dim=1).squeeze()  # [H, W]
    heatmap = torch.relu(heatmap)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap = heatmap.cpu().numpy()
    heatmap = cv2.resize(heatmap, (227, 227))
    return heatmap


# --- STREAMLIT APP ---
st.set_page_config(page_title="Vegetable Classifier with Grad-CAM", layout="centered")
st.title("🍄 Vegetable Classifier with Grad-CAM")
st.write("Upload an image of cucumber, eggplant, or mushroom.")

class_list = ['cucumber', 'eggplant', 'mushroom']

@st.cache_resource
def load_model():
    model = ImageModel()
    model.load_state_dict(torch.load(r'E:\Image Segmentation\GradCAM\saved_model\best_weights.pt', map_location='cpu'))
    model.eval()
    return model

try:
    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', width=400)

    transform = A.Compose([
        A.Resize(227, 227),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    input_array = np.array(image)
    transformed = transform(image=input_array)
    input_tensor = transformed['image'].unsqueeze(0)  # [1, 3, 227, 227]

    # --- 1. Clean prediction (no gradients) ---
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(logits, dim=1).item()
        confidence = probs[0][pred_idx].item() * 100

    # --- 2. Grad-CAM pass (with gradients) ---
    # Crucial: make input require gradients
    input_tensor.requires_grad_(True)

    try:
        heatmap = get_gradcam(model, input_tensor, pred_idx)
    except Exception as e:
        st.error(f"Grad-CAM failed: {e}")
        heatmap = np.zeros((227, 227))  # fallback black heatmap

    # --- Overlay Visualization ---
    img_resized = image.resize((227, 227))
    img_array = np.array(img_resized) / 255.0

    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0

    overlay = 0.6 * img_array + 0.4 * heatmap_color
    overlay = np.clip(overlay, 0, 1)

    # --- Display Results ---
    col1, col2 = st.columns(2)
    with col1:
        st.image(img_resized, caption="Input (227x227)", width=300)
    with col2:
        st.image(overlay, caption="Grad-CAM Overlay", width=300)

    st.subheader(f"**Prediction: {class_list[pred_idx].upper()}**")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.markdown("### All Class Probabilities")
    for i, cls in enumerate(class_list):
        st.progress(probs[0][i].item())
        st.caption(f"{cls.capitalize()}: {probs[0][i].item()*100:.2f}%")

st.info("Red areas in the Grad-CAM overlay indicate regions the model focused on most for its prediction.")