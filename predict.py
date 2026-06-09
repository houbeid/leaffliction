import os
import sys
import json
import zipfile
import argparse
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms


MODEL_ZIP = "model.zip"
MODEL_FILE = "model.pth"
CLASSES_FILE = "classes.json"
IMAGE_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model_zip(zip_path):
    """Charge model.zip et retourne poids + classes."""
    if not os.path.exists(zip_path):
        print(f"[ERROR] model.zip introuvable : {zip_path}")
        sys.exit(1)

    print(f"[INFO] Chargement de {zip_path}...")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = zf.namelist()
        model_name = next(
            (n for n in names if n.endswith('model.pth')), None
        )
        classes_name = next(
            (n for n in names if n.endswith('classes.json')), None
        )
        if not model_name:
            print(f"[ERROR] model.pth introuvable. Contenu : {names}")
            sys.exit(1)
        if not classes_name:
            print("[ERROR] classes.json introuvable.")
            sys.exit(1)
        with zf.open(model_name) as src, open(MODEL_FILE, 'wb') as dst:
            dst.write(src.read())
        with zf.open(classes_name) as src, open(CLASSES_FILE, 'wb') as dst:
            dst.write(src.read())

    try:
        weights = torch.load(MODEL_FILE, map_location=DEVICE,
                             weights_only=True)
        with open(CLASSES_FILE, 'r') as f:
            classes_data = json.load(f)
        classes = classes_data['classes']
        label_to_idx = classes_data['label_to_idx']
    finally:
        if os.path.exists(MODEL_FILE):
            os.remove(MODEL_FILE)
        if os.path.exists(CLASSES_FILE):
            os.remove(CLASSES_FILE)

    print(f"[INFO] {len(classes)} classes chargees")
    return weights, classes, label_to_idx


def build_model(weights, num_classes):
    """Reconstruit ResNet18 avec les poids entraines."""
    print("[INFO] Reconstruction du modele ResNet18...")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(weights)
    model.eval()
    model = model.to(DEVICE)
    print("[INFO] Modele charge et pret")
    return model


def prepare_image(image_path):
    """Charge et prepare l'image pour ResNet18."""
    if not os.path.exists(image_path):
        print(f"[ERROR] Image introuvable : {image_path}")
        sys.exit(1)

    pil_image = Image.open(image_path).convert('RGB')
    cv2_image = cv2.imread(image_path)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    tensor = transform(pil_image)
    tensor = tensor.unsqueeze(0)
    tensor = tensor.to(DEVICE)

    return tensor, pil_image, cv2_image


def predict(model, tensor, classes):
    """Forward pass et retourne top3 predictions."""
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top3_probs, top3_idx = torch.topk(probs, 3)

        predicted_class = classes[top3_idx[0].item()]
        confidence = top3_probs[0].item() * 100
        top3 = [
            (classes[top3_idx[i].item()], top3_probs[i].item() * 100)
            for i in range(3)
        ]

    return predicted_class, confidence, top3


def display_prediction(image_path, pil_image, cv2_image,
                       predicted_class, confidence, top3):
    """Affiche image originale + Gaussian Blur + prediction."""
    filename = os.path.basename(image_path)

    blur_image = cv2.GaussianBlur(cv2_image, (5, 5), 0)
    blur_rgb = cv2.cvtColor(blur_image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    color = 'green' if 'healthy' in predicted_class else 'red'
    fig.suptitle(
        f"Prediction : {predicted_class}  ({confidence:.1f}%)\n"
        f"Image : {filename}",
        fontsize=14, fontweight='bold', color=color
    )

    axes[0].imshow(pil_image)
    axes[0].set_title("Image originale", fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(blur_rgb)
    axes[1].set_title("Gaussian Blur", fontsize=12)
    axes[1].axis('off')

    top3_text = "Top 3 predictions :\n"
    for i, (cls, prob) in enumerate(top3):
        top3_text += f"  {i+1}. {cls:<30} : {prob:.1f}%\n"

    fig.text(
        0.5, 0.02, top3_text, ha='center', fontsize=10,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    )

    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.show()


def eval_model(model, classes, label_to_idx, src_folder, count):
    """Evalue le modele sur count images par classe."""
    VALID_EXT = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

    correct = 0
    total = 0

    print(f"\n[INFO] Evaluation sur {count} images par classe...")
    print(f"       dossier : {src_folder}\n")

    for plant in sorted(os.listdir(src_folder)):
        plant_path = os.path.join(src_folder, plant)
        if not os.path.isdir(plant_path):
            continue

        for label in sorted(os.listdir(plant_path)):
            if label not in label_to_idx:
                continue
            label_path = os.path.join(plant_path, label)
            if not os.path.isdir(label_path):
                continue

            images = [
                f for f in sorted(os.listdir(label_path))
                if f.endswith(VALID_EXT)
            ][:count]

            cls_correct = 0
            cls_total = 0

            for filename in images:
                img_path = os.path.join(label_path, filename)
                try:
                    t, _, _ = prepare_image(img_path)
                    pred, _, _ = predict(model, t, classes)
                    cls_total += 1
                    total += 1
                    if pred == label:
                        cls_correct += 1
                        correct += 1
                except Exception:
                    continue

            if cls_total > 0:
                cls_acc = cls_correct / cls_total * 100
                status = "OK" if cls_acc >= 90 else "!!"
                print(f"  [{status}] {label:<30} : "
                      f"{cls_correct}/{cls_total} ({cls_acc:.1f}%)")

    accuracy = correct / total * 100 if total > 0 else 0
    print(f"\n{'='*55}")
    print(f"  ACCURACY GLOBALE : {correct}/{total} = {accuracy:.1f}%")
    print(f"  Resultat : {'> 90% OK' if accuracy >= 90 else '< 90% !!'}")
    print(f"{'='*55}\n")

    return accuracy


def build_parser():
    """Construit le parser d'arguments."""
    parser = argparse.ArgumentParser(
        prog='predict.py',
        description="Predit la maladie d'une feuille",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Exemples :
  python predict.py image.JPG
  python predict.py --eval ./images/ --count 100
        """
    )

    parser.add_argument(
        'image',
        nargs='?',
        default=None,
        help="Chemin vers l'image a analyser"
    )

    parser.add_argument(
        '--model',
        default=MODEL_ZIP,
        help=f'Chemin vers model.zip (defaut: {MODEL_ZIP})'
    )

    parser.add_argument(
        '--eval',
        metavar='SRC',
        default=None,
        help="Mode evaluation : dossier images/"
    )

    parser.add_argument(
        '--count',
        type=int,
        default=100,
        help="Nombre d'images par classe en mode eval (defaut: 100)"
    )

    return parser


if __name__ == '__main__':

    parser = build_parser()
    args = parser.parse_args()

    print(f"[INFO] Modele : {args.model}")
    print(f"[INFO] Device : {DEVICE}\n")

    weights, classes, label_to_idx = load_model_zip(args.model)
    model = build_model(weights, num_classes=len(classes))

    if args.eval:
        eval_model(model, classes, label_to_idx, args.eval, args.count)
        sys.exit(0)

    if not args.image:
        print("[ERROR] Fournir une image ou utiliser --eval")
        print("        python predict.py image.JPG")
        print("        python predict.py --eval ./images/ --count 100")
        sys.exit(1)

    print(f"[INFO] Image : {args.image}")

    tensor, pil_image, cv2_image = prepare_image(args.image)
    predicted_class, confidence, top3 = predict(model, tensor, classes)

    print(f"\n{'='*50}")
    print("  RESULTAT DE LA PREDICTION")
    print(f"{'='*50}")
    print(f"  Maladie   : {predicted_class}")
    print(f"  Confiance : {confidence:.1f}%")
    print("\n  Top 3 :")
    for i, (cls, prob) in enumerate(top3):
        print(f"    {i+1}. {cls:<30} : {prob:.1f}%")
    print(f"{'='*50}\n")

    display_prediction(
        image_path=args.image,
        pil_image=pil_image,
        cv2_image=cv2_image,
        predicted_class=predicted_class,
        confidence=confidence,
        top3=top3
    )
