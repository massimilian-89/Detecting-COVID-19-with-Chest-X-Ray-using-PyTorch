import torch
import torch.nn as nn
import torchvision
from PIL import Image
import gradio as gr
import numpy as np
from matplotlib import cm

# -------- DEVICE --------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# -------- MODEL --------
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 3)

# ⚠️ If you saved your model, load it here:
# model.load_state_dict(torch.load("model.pth", map_location=device))

model = model.to(device)
model.eval()

# -------- TRANSFORM --------
test_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((224, 224)),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
])

# -------- CAM CLASS --------
class CAM:
    def __init__(self, model):
        self.model = model
        self.model.layer4.register_forward_hook(self.hook)
        self.features = None
        self.weights = model.fc.weight

    def hook(self, module, input, output):
        self.features = output.detach()

    def generate(self, class_idx):
        features = self.features.squeeze(0)
        weights = self.weights[class_idx]

        cam = torch.zeros(features.shape[1:], device=features.device)

        for i, w in enumerate(weights):
            cam += w * features[i]

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = (cam * 255).int()

        return cam.cpu().numpy()

    def visualize(self, class_idx, img, alpha=0.6):
        cam = self.generate(class_idx)
        heatmap = cm.jet(cam / 255.0)[:, :, :3] * 255
        heatmap = heatmap.astype("uint8")

        heatmap_img = Image.fromarray(heatmap).resize(img.size)
        return Image.blend(img, heatmap_img, alpha)

cam = CAM(model)

# -------- EXPLANATION --------
def explain(pred_class, confidence):
    return f"""
Prediction: {pred_class}

Confidence: {confidence:.2f}

Explanation:
The model analyzed lung regions and identified patterns consistent with {pred_class}.
Highlighted regions show areas that influenced the decision.
⚠️ This is not a medical diagnosis.
"""

# -------- PREDICTION PIPELINE --------
def predict_and_explain(image):
    img = image.convert("RGB")

    input_tensor = test_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    classes = ["normal", "viral", "covid"]
    pred_class = classes[pred.item()]
    confidence = conf.item()

    cam_img = cam.visualize(pred.item(), img)
    explanation = explain(pred_class, confidence)

    return cam_img, explanation

# -------- GUI --------
demo = gr.Interface(
    fn=predict_and_explain,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Image(label="CAM Visualization"),
        gr.Textbox(label="Prediction & Explanation")
    ],
    title="Chest X-Ray AI Analyzer",
    description="Upload an X-ray image to get prediction + explanation."
)

if __name__ == "__main__":
    demo.launch()