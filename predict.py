import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tkinter import Tk, filedialog
from model_definition import FishDiseaseModel

# =========================
# CONFIG
# =========================
DEVICE = torch.device("cpu")
MODEL_PATH = "best_fish_model.pth"

# ⚠️ MUST exactly match training order
CLASS_NAMES = [
    "Bacterial Red disease",
    "Bacterial diseases - Aeromoniasis", 
    "Bacterial gill disease",
    "Fungal diseases Saprolegniasis",
    "Healthy Fish",
    "NOT_FISH",
    "Parasitic diseases",
    "Viral diseases White tail disease"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load model
model = FishDiseaseModel(len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"✅ Model loaded: {MODEL_PATH}")

# =========================
# GRADCAM HOOKS
# =========================
activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

# Register hooks on the final conv layer of your backbone
target_layer = model.backbone.layer4
hook_f = target_layer.register_forward_hook(forward_hook)
hook_b = target_layer.register_full_backward_hook(backward_hook)

# =========================
# PREDICTION FUNCTION
# =========================
def predict_image(image_path, confidence_threshold=0.65):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    pred_class = CLASS_NAMES[predicted.item()]
    conf_score = confidence.item()
    
    # Top 3 for debugging
    top3_vals, top3_idxs = torch.topk(probs, 3, dim=1)
    top3_classes = [CLASS_NAMES[i] for i in top3_idxs[0].cpu().numpy()]
    top3_probs = top3_vals[0].cpu().numpy()
    
    # Rejection logic
    is_not_fish = False
    final_class = pred_class
    
    if pred_class == "NOT_FISH":
        is_not_fish = True
    elif "NOT_FISH" in top3_classes[:2] and conf_score < 0.75:
        is_not_fish = True
        final_class = "NOT_FISH"
    elif conf_score < confidence_threshold:
        is_not_fish = True
        final_class = "Uncertain / Not a Fish"
    
    return {
        "is_fish": not is_not_fish,
        "predicted_class": final_class,
        "confidence": conf_score,
        "class_idx": predicted.item(),
        "top3": list(zip(top3_classes, top3_probs))
    }

# =========================
# GRADCAM GENERATOR
# =========================
def compute_gradcam(image_path, model, class_idx):
    image_pil = Image.open(image_path).convert("RGB")
    original_np = np.array(image_pil)
    
    input_tensor = transform(image_pil).unsqueeze(0).to(DEVICE)
    input_tensor.requires_grad_(True)
    
    model.zero_grad()
    outputs = model(input_tensor)
    outputs[0][class_idx].backward()
    
    # Extract gradients & activations
    grads = gradients.cpu().detach().numpy()[0]
    acts = activations.cpu().detach().numpy()[0]
    
    # Compute CAM
    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * acts[i]
        
    cam = np.maximum(cam, 0)  # ReLU
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (224, 224))
    
    # Create heatmap & overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    original_resized = cv2.resize(original_np, (224, 224))
    overlay = cv2.addWeighted(heatmap, 0.4, original_resized, 0.6, 0)
    
    # Draw bounding box around infected/high-activation area
    gray_cam = np.uint8(255 * (cam > 0.3))  # Threshold for active regions
    contours, _ = cv2.findContours(gray_cam, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 255, 0), 3)
        
    return original_np, overlay

# =========================
# MAIN UI & DISPLAY
# =========================
def main():
    root = Tk()
    root.withdraw()
    
    image_path = filedialog.askopenfilename(
        title="Select Fish Image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
    )
    
    if not image_path:
        print("⚠ No image selected.")
        return
    
    print("🔄 Analyzing...")
    result = predict_image(image_path, confidence_threshold=0.65)
    
    print("\n" + "="*50)
    if result["is_fish"]:
        print(f"✅ FISH DETECTED: {result['predicted_class']}")
        print(f"   Confidence: {result['confidence']:.1%}")
        
        print("\n🔍 Top 3 Predictions:")
        for cls, prob in result["top3"]:
            print(f"   {cls:35s} → {prob:.3f}")
    else:
        print(f"❌ NOT A FISH: {result['predicted_class']}")
        print(f"   Confidence: {result['confidence']:.1%}")
    print("="*50)
    
    # Display Visualization
    show = input("\n🖼 Show Grad-CAM visualization? (y/n): ").strip().lower() == 'y'
    if show:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(Image.open(image_path).convert("RGB"))
        plt.title("Original Image")
        plt.axis("off")
        
        if result["is_fish"]:
            orig, overlay = compute_gradcam(image_path, model, result["class_idx"])
            
            plt.subplot(1, 3, 2)
            plt.imshow(overlay)
            plt.title("Grad-CAM Heatmap")
            plt.axis("off")
            
            # Highlight infected area
            plt.subplot(1, 3, 3)
            gray = cv2.cvtColor(overlay, cv2.COLOR_RGB2GRAY)
            _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            infected = orig.copy()
            if contours:
                cv2.drawContours(infected, contours, -1, (0, 255, 0), 2)
            plt.imshow(infected)
            plt.title(f"Infected Area\n{result['predicted_class']}")
            plt.axis("off")
        else:
            plt.subplot(1, 3, 2)
            plt.imshow(np.zeros((224, 224, 3), dtype=np.uint8))
            plt.title("No Disease Area\n(Not a Fish)")
            plt.axis("off")
            plt.subplot(1, 3, 3)
            plt.imshow(np.zeros((224, 224, 3), dtype=np.uint8))
            plt.title("N/A")
            plt.axis("off")
            
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()