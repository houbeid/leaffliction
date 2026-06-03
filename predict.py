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

# ============================================================
#  predict.py
#
#  Usage :
#    python predict.py ./Apple/apple_healthy/image.JPG
#    python predict.py -h
#
#  Ce que fait ce programme :
#    1. Charge model.zip (poids + classes)
#    2. Reconstruit le modèle ResNet18
#    3. Prépare l'image (resize, tensor, normalize)
#    4. Forward pass → 8 scores
#    5. Softmax → probabilités
#    6. Affiche image originale + blur + prédiction
# ============================================================

# ── Settings ──
MODEL_ZIP = "model.zip"
MODEL_FILE = "model.pth"
CLASSES_FILE = "classes.json"
IMAGE_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
#  ÉTAPE 1 — Charger model.zip
# ============================================================

def load_model_zip(zip_path):
    """
    Charge le modèle et les classes depuis model.zip.

    model.zip contient :
      model.pth     → les poids du modèle entraîné
      classes.json  → la liste des maladies + mapping index

    Process :
      A. Ouvrir le .zip
      B. Extraire les fichiers temporairement
      C. Charger les poids avec torch.load()
      D. Charger les classes avec json.load()
      E. Supprimer les fichiers temporaires

    Input  : chemin vers model.zip
    Output :
      weights      : dictionnaire des poids du modèle
      classes      : liste des classes ['Apple_healthy', ...]
      label_to_idx : {'Apple_healthy': 0, ...}
    """
    if not os.path.exists(zip_path):
        print(f"[ERROR] model.zip introuvable : {zip_path}")
        print("        Lance d'abord : python train.py ./images/")
        sys.exit(1)

    print(f"[INFO] Chargement de {zip_path}...")

    # ── A+B : ouvrir et extraire ──
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extract(MODEL_FILE)    # extrait model.pth
        zf.extract(CLASSES_FILE)  # extrait classes.json

    # ── C : charger les poids ──
    weights = torch.load(MODEL_FILE, map_location=DEVICE)

    # ── D : charger les classes ──
    with open(CLASSES_FILE, 'r') as f:
        classes_data = json.load(f)

    classes = classes_data['classes']
    label_to_idx = classes_data['label_to_idx']

    # ── E : supprimer les fichiers temporaires ──
    os.remove(MODEL_FILE)
    os.remove(CLASSES_FILE)

    print(f"[INFO] {len(classes)} classes chargées : {classes}")

    return weights, classes, label_to_idx


# ============================================================
#  ÉTAPE 2 — Reconstruire le modèle
# ============================================================

def build_model(weights, num_classes):
    """
    Reconstruit ResNet18 et charge les poids entraînés.

    On recrée EXACTEMENT la même architecture que train.py :
      1. ResNet18 sans poids pré-entraînés
         (on va charger nos propres poids)
      2. Remplacer FC : Linear(512 → num_classes)
      3. Charger les poids sauvegardés (model.pth)
      4. model.eval() → mode prédiction

    Pourquoi model.eval() ?
      → désactive Dropout et BatchNorm training mode
      → résultats reproductibles et corrects
      → pas de calcul de gradient nécessaire

    Input  :
      weights     : dictionnaire des poids (depuis model.pth)
      num_classes : nombre de maladies (8)

    Output :
      model : ResNet18 prêt pour la prédiction
    """

    print("[INFO] Reconstruction du modèle ResNet18...")

    # ── 1 : créer l'architecture ──
    # weights=None car on va charger nos propres poids
    model = models.resnet18(weights=None)

    # ── 2 : remplacer FC ──
    # DOIT être identique à train.py
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # ── 3 : charger les poids entraînés ──
    # load_state_dict() restaure tous les poids sauvegardés
    model.load_state_dict(weights)

    # ── 4 : mode évaluation ──
    model.eval()
    model = model.to(DEVICE)

    print("[INFO] Modèle chargé et prêt ✅")

    return model


# ============================================================
#  ÉTAPE 3 — Préparer l'image
# ============================================================

def prepare_image(image_path):
    """
    Charge et prépare l'image pour ResNet18.

    Même pipeline que LeafDataset dans train.py :
      Resize(224×224) → ToTensor → Normalize(ImageNet stats)

    Puis on ajoute une dimension batch :
      (3, 224, 224) → (1, 3, 224, 224)
      car le modèle attend toujours un batch

    Input  : chemin vers l'image
    Output :
      tensor      : tensor (1, 3, 224, 224) prêt pour ResNet
      pil_image   : PIL Image originale (pour affichage)
      cv2_image   : numpy array BGR (pour Gaussian Blur)
    """

    if not os.path.exists(image_path):
        print(f"[ERROR] Image introuvable : {image_path}")
        sys.exit(1)

    # ── Charger l'image ──
    pil_image = Image.open(image_path).convert('RGB')
    cv2_image = cv2.imread(image_path)

    # ── Pipeline de transformation ──
    # IDENTIQUE à LeafDataset dans train.py
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ── Appliquer la transformation ──
    tensor = transform(pil_image)         # shape : (3, 224, 224)

    # ── Ajouter dimension batch ──
    # unsqueeze(0) ajoute une dimension en position 0
    # (3, 224, 224) → (1, 3, 224, 224)
    tensor = tensor.unsqueeze(0)          # shape : (1, 3, 224, 224)
    tensor = tensor.to(DEVICE)

    return tensor, pil_image, cv2_image


# ============================================================
#  ÉTAPE 4+5 — Prédiction
# ============================================================

def predict(model, tensor, classes):
    """
    Effectue le forward pass et retourne la prédiction.

    Process :
      A. Forward pass : tensor → ResNet18 → 8 scores (logits)
      B. Softmax : logits → probabilités (somme = 1)
      C. Top 3   : les 3 maladies les plus probables

    torch.no_grad() :
      → pas de calcul de gradient
      → plus rapide
      → économise la mémoire
      → les poids ne changent pas

    Input  :
      model   : ResNet18 entraîné
      tensor  : image préparée (1, 3, 224, 224)
      classes : liste des classes

    Output :
      predicted_class : nom de la maladie prédite
      confidence      : probabilité en % (ex: 94.3)
      top3            : liste des 3 meilleures prédictions
    """

    with torch.no_grad():

        # ── A : Forward pass ──
        outputs = model(tensor)           # shape : (1, 8)

        # ── B : Softmax → probabilités ──
        probs = torch.softmax(outputs, dim=1)  # shape : (1, 8)
        probs = probs[0]                        # shape : (8,)

        # ── C : Top 3 prédictions ──
        # torch.topk(probs, 3) retourne les 3 plus grandes valeurs
        # et leurs indices
        top3_probs, top3_idx = torch.topk(probs, 3)

        # Classe prédite = index avec probabilité maximale
        predicted_idx = top3_idx[0].item()
        predicted_class = classes[predicted_idx]
        confidence = top3_probs[0].item() * 100

        # Top 3 sous forme de liste lisible
        top3 = [
            (classes[top3_idx[i].item()], top3_probs[i].item() * 100)
            for i in range(3)
        ]

    return predicted_class, confidence, top3


# ============================================================
#  ÉTAPE 6 — Affichage
# ============================================================

def display_prediction(image_path, pil_image, cv2_image,
                       predicted_class, confidence, top3):
    """
    Affiche l'image originale + Gaussian Blur + prédiction.

    Layout matplotlib :
      ┌──────────────────────────────┐
      │  Original  │  Gaussian Blur  │
      │            │                 │
      │   [photo]  │   [photo floue] │
      └──────────────────────────────┘
      Prédiction : Apple_Black_rot (94.3%)

      Top 3 :
        1. Apple_Black_rot : 94.3%
        2. Apple_scab      :  3.1%
        3. Apple_rust      :  1.8%

    Input :
      image_path      : chemin de l'image
      pil_image       : image originale PIL
      cv2_image       : image numpy BGR
      predicted_class : maladie prédite
      confidence      : % de confiance
      top3            : 3 meilleures prédictions
    """

    filename = os.path.basename(image_path)

    # ── Appliquer Gaussian Blur pour affichage ──
    blur_image = cv2.GaussianBlur(cv2_image, (5, 5), 0)
    blur_rgb = cv2.cvtColor(blur_image, cv2.COLOR_BGR2RGB)

    # ── Créer la figure matplotlib ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Prédiction : {predicted_class}  ({confidence:.1f}%)\n"
        f"Image : {filename}",
        fontsize=14,
        fontweight='bold',
        color='green' if 'healthy' in predicted_class else 'red'
    )

    # ── Image originale ──
    axes[0].imshow(pil_image)
    axes[0].set_title("Image originale", fontsize=12)
    axes[0].axis('off')

    # ── Image avec Gaussian Blur ──
    axes[1].imshow(blur_rgb)
    axes[1].set_title("Gaussian Blur", fontsize=12)
    axes[1].axis('off')

    # ── Afficher Top 3 en bas ──
    top3_text = "Top 3 prédictions :\n"
    for i, (cls, prob) in enumerate(top3):
        top3_text += f"  {i+1}. {cls:<30} : {prob:.1f}%\n"

    fig.text(
        0.5, 0.02,
        top3_text,
        ha='center',
        fontsize=10,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    )

    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.show()


# ============================================================
#  ARGUMENT PARSER
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser(
        prog='predict.py',
        description='Prédit la maladie d\'une feuille',
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Exemples :
  python predict.py ./Apple/apple_healthy/image.JPG
  python predict.py ./images/Apple/Apple_Black_rot/image.JPG
        """
    )

    parser.add_argument(
        'image',
        help='Chemin vers l\'image à analyser'
    )

    parser.add_argument(
        '--model',
        default=MODEL_ZIP,
        help=f'Chemin vers model.zip (défaut: {MODEL_ZIP})'
    )

    return parser


# ============================================================
#  MAIN
# ============================================================

if __name__ == '__main__':

    parser = build_parser()
    args = parser.parse_args()

    print(f"\n[INFO] Image  : {args.image}")
    print(f"[INFO] Modèle : {args.model}")
    print(f"[INFO] Device : {DEVICE}\n")

    # ── Étape 1 : charger model.zip ──
    weights, classes, label_to_idx = load_model_zip(args.model)

    # ── Étape 2 : reconstruire le modèle ──
    model = build_model(weights, num_classes=len(classes))

    # ── Étape 3 : préparer l'image ──
    tensor, pil_image, cv2_image = prepare_image(args.image)

    # ── Étape 4+5 : prédiction ──
    predicted_class, confidence, top3 = predict(model, tensor, classes)

    # ── Afficher le résultat en terminal ──
    print(f"\n{'='*50}")
    print("  RÉSULTAT DE LA PRÉDICTION")
    print(f"{'='*50}")
    print(f"  Maladie   : {predicted_class}")
    print(f"  Confiance : {confidence:.1f}%")
    print("\n  Top 3 :")
    for i, (cls, prob) in enumerate(top3):
        print(f"    {i+1}. {cls:<30} : {prob:.1f}%")
    print(f"{'='*50}\n")

    # ── Étape 6 : affichage matplotlib ──
    display_prediction(
        image_path=args.image,
        pil_image=pil_image,
        cv2_image=cv2_image,
        predicted_class=predicted_class,
        confidence=confidence,
        top3=top3
    )
