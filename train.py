import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

# ✅ MUST be at top before importing model
if __name__ == '__main__':
    from model_definition import FishDiseaseModel

    # =========================
    # CONFIG
    # =========================
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {DEVICE}", flush=True)

    DATA_DIR = "data/fishdiseasedataset"
    train_dir = os.path.join(DATA_DIR, "Train")
    test_dir = os.path.join(DATA_DIR, "Test")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 🪟 WINDOWS FIX: num_workers=0 avoids spawn errors
    # For small datasets like 2,500 images, this won't significantly slow training
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}", flush=True)

    # ✅ ResNet-50 + OS-ELM model
    model = FishDiseaseModel(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Freeze backbone initially, train only OSELM classifier
    for param in model.backbone.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    # =========================
    # EVALUATION
    # =========================
    def evaluate(model, loader, criterion, device):
        model.eval()
        total_loss, correct, total = 0, 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return total_loss / len(loader), correct / total, all_preds, all_labels

    # =========================
    # TRAINING
    # =========================
    EPOCHS = 25
    EARLY_STOP_PATIENCE = 5
    best_val_acc = 0
    patience_counter = 0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    print("\nPhase 1: Training OS-ELM classifier (backbone frozen)...\n", flush=True)

    for epoch in range(EPOCHS):
        # --- Train ---
        model.train()
        running_loss, correct, total = 0, 0, 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        
        # --- Validate ---
        val_loss, val_acc, val_preds, val_labels = evaluate(model, test_loader, criterion, DEVICE)
        
        # --- Log ---
        print(f"Epoch [{epoch+1:02d}] Train: {train_loss:.4f} | {train_acc:.3f}  "
              f"Val: {val_loss:.4f} | {val_acc:.3f}", flush=True)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # --- Early Stopping & Checkpoint ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_fish_model.pth")
            patience_counter = 0
            print("  New best model saved!", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n⚠ Early stopping at epoch {epoch+1}")
                break
        
        # --- Phase 2: Unfreeze backbone after 8 epochs ---
        if epoch == 7 and val_acc > 0.7:
            print("\nPhase 2: Fine-tuning entire model (lower LR)...\n")
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer = optim.Adam([
                {'params': model.backbone.parameters(), 'lr': 1e-5},
                {'params': model.classifier.parameters(), 'lr': 1e-4}
            ], weight_decay=1e-4)

    # =========================
    # PLOTS
    # =========================
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train", linewidth=2)
    plt.plot(val_losses, label="Validation", linewidth=2)
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train", linewidth=2)
    plt.plot(val_accs, label="Validation", linewidth=2)
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    # plt.show() # Commented out for background training

    # =========================
    # FINAL REPORT
    # =========================
    print("\nFinal Evaluation on Test Set:")
    model.load_state_dict(torch.load("best_fish_model.pth", map_location=DEVICE))
    final_loss, final_acc, final_preds, final_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Test Accuracy: {final_acc:.3f} | Loss: {final_loss:.4f}\n")
    print("Classification Report:")
    print(classification_report(final_labels, final_preds, target_names=class_names, zero_division=0))

    # =========================
    # PREDICTION FUNCTION
    # =========================
    def predict_image(image_path, threshold=0.70):
        """Fast CPU prediction with explicit NOT_FISH handling"""
        import torch.nn.functional as F
        from PIL import Image
        
        model.eval()
        image = Image.open(image_path).convert("RGB")
        input_tensor = test_transform(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
        
        pred_class = class_names[predicted.item()]
        conf_score = confidence.item()
        
        # ✅ Updated: Handle uppercase NOT_FISH from your dataset
        not_fish_keywords = ["not_fish", "not-fish", "non_fish", "background", "other", "notfish"]
        if any(kw in pred_class.lower() for kw in not_fish_keywords):
            return {"is_fish": False, "class": pred_class, "confidence": conf_score}
        
        if conf_score < threshold:
            return {"is_fish": False, "class": "Uncertain", "confidence": conf_score}
        
        return {"is_fish": True, "class": pred_class, "confidence": conf_score}

    # Quick demo on a random test image
    if len(test_dataset) > 0:
        import random, numpy as np
        from PIL import Image
        idx = random.randint(0, len(test_dataset)-1)
        img, label = test_dataset[idx]
        
        temp_path = "temp_demo.jpg"
        inv_norm = transforms.Normalize(
            mean=[-m/s for m,s in zip([0.485,0.456,0.406],[0.229,0.224,0.225])],
            std=[1/s for s in [0.229,0.224,0.225]]
        )
        img_denorm = inv_norm(img)
        img_np = (img_denorm.numpy().transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
        Image.fromarray(img_np).save(temp_path)
        
        print(f"\nDemo prediction on test image #{idx}:")
        result = predict_image(temp_path, threshold=0.70)
        if result["is_fish"]:
            print(f"✅ {result['class']} ({result['confidence']:.1%})")
        else:
            print(f"❌ {result['class']} ({result['confidence']:.1%})")
        
        os.remove(temp_path)

    print("\nTraining complete! Model saved as 'best_fish_model.pth'")