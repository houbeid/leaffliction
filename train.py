import os
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import json
import zipfile
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
NUM_AUGMENT = 5
AUGMENTED_DIR = "augmented"
IMAGE_SIZE = 224
BATCH_SIZE = 32
TRAIN_SPLIT = 0.8
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

EPOCHS = 20
LEARNING_RATE = 0.001


OUTPUT_ZIP = "model.zip"
MODEL_FILE = "model.pth"
CLASSES_FILE = "classes.json"
STATS_FILE = "training_stats.json"


def scan_dataset(source_folder):
    """
    Parcourt le dossier source et collecte :
    - le chemin de chaque image
    - son label (nom du sous-dossier)

    Retourne :
      image_paths  : liste de tuples (chemin, label)
      classes      : liste triée des classes trouvées
      label_to_idx : dict qui mappe label → index numérique
                     ex: {'Apple_healthy': 0, 'Apple_Black_rot': 1}
    """

    # ── Vérifier que le dossier existe ──
    if not os.path.exists(source_folder):
        print(f"[ERROR] Dossier introuvable : {source_folder}")
        sys.exit(1)

    image_paths = []
    classes = set()

    # ── Niveau 1 : dossiers plantes (Apple, Grape) ──
    for plant in sorted(os.listdir(source_folder)):
        plant_path = os.path.join(source_folder, plant)

        if not os.path.isdir(plant_path):
            continue

        # ── Niveau 2 : dossiers maladies ──
        # Apple_healthy, Apple_Black_rot...
        for label in sorted(os.listdir(plant_path)):
            label_path = os.path.join(plant_path, label)

            if not os.path.isdir(label_path):
                continue

            # Ajouter cette classe
            classes.add(label)

            # ── Parcourir les images dans ce dossier ──
            for filename in sorted(os.listdir(label_path)):
                if filename.endswith(VALID_EXTENSIONS):
                    full_path = os.path.join(label_path, filename)
                    image_paths.append((full_path, label))

    classes = sorted(list(classes))
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    return image_paths, classes, label_to_idx


def augment_images(image_paths, classes, augmented_dir):

    print("\n[INFO] Augmentation des images...")
    print(f"       → {NUM_AUGMENT} images augmentées par originale")

    for cls in classes:
        os.makedirs(os.path.join(augmented_dir, cls), exist_ok=True)

    augment_list = [
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.RandomVerticalFlip(p=1.0),

        transforms.RandomRotation(degrees=(90, 90)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.Compose([
            transforms.RandomRotation(degrees=45),
            transforms.RandomHorizontalFlip(p=1.0),
        ]),
    ]
    all_paths = list(image_paths)
    aug_count = 0

    # ── Appliquer les transformations sur chaque image ──
    for img_path, label in image_paths:
        try:
            # Charger l'image avec PIL
            img = Image.open(img_path).convert('RGB')

            # Extraire le nom sans extension
            name, ext = os.path.splitext(os.path.basename(img_path))

            # Appliquer chaque transformation
            for i, transform in enumerate(augment_list[:NUM_AUGMENT]):

                # Appliquer la transformation
                aug_img = transform(img)
                aug_name = f"{name}_aug{i}{ext}"
                aug_path = os.path.join(augmented_dir, label, aug_name)

                # Sauvegarder l'image augmentée
                aug_img.save(aug_path)

                # Ajouter dans la liste
                all_paths.append((aug_path, label))
                aug_count += 1

        except Exception as e:
            print(f"  [WARNING] Impossible d'augmenter {img_path} : {e}")

    print(f"       → {aug_count} images augmentées créées")
    total = len(all_paths)
    print(f"       → {total} images au total (originales + augmentées)")

    return all_paths


class LeafDataset(Dataset):

    def __init__(self, image_paths, label_to_idx):
        """
        image_paths  : liste de tuples (chemin, label)
        label_to_idx : dict  {label: index}
        """
        self.image_paths = image_paths
        self.label_to_idx = label_to_idx

        # Pipeline de transformation appliqué à chaque image
        self.transform = transforms.Compose([

            # 1. Redimensionner à 224×224
            # ResNet attend exactement cette taille en entrée
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

            # 2. Convertir PIL Image → tensor PyTorch
            # PIL  : shape (H, W, C), valeurs 0→255
            # tensor : shape (C, H, W), valeurs 0.0→1.0
            transforms.ToTensor(),

            # 3. Normaliser avec les stats ImageNet
            # Pour chaque canal : (valeur - mean) / std
            # Canal R : (valeur - 0.485) / 0.229
            # Canal G : (valeur - 0.456) / 0.224
            # Canal B : (valeur - 0.406) / 0.225
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path, label = self.image_paths[idx]

        # Charger l'image avec PIL
        image = Image.open(img_path).convert('RGB')

        # Appliquer les transformations
        # PIL Image → tensor normalisé 224×224
        tensor = self.transform(image)

        # Convertir le label string en index numérique
        # "Apple_healthy" → 1
        label_idx = self.label_to_idx[label]

        return tensor, label_idx


def create_dataloaders(all_paths, label_to_idx):

    # Mélanger tous les chemins aléatoirement
    indices = list(range(len(all_paths)))
    np.random.shuffle(indices)

    # Diviser en train (80%) et validation (20%)
    split = int(len(indices) * TRAIN_SPLIT)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_paths = [all_paths[i] for i in train_idx]
    val_paths = [all_paths[i] for i in val_idx]

    print("\n[INFO] Division train/val :")
    pct_train = f"{TRAIN_SPLIT*100:.0f}"
    pct_val = f"{(1-TRAIN_SPLIT)*100:.0f}"
    print(f"       → Train : {len(train_paths)} images ({pct_train}%)")
    print(f"       → Val   : {len(val_paths)} images ({pct_val}%)")

    # Créer les Dataset objects
    train_dataset = LeafDataset(train_paths, label_to_idx)
    val_dataset = LeafDataset(val_paths,   label_to_idx)

    # Créer les DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,     # mélange à chaque epoch
        num_workers=0         # 0 = pas de parallélisme
        # (plus stable sur Windows)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,    # pas besoin de mélanger la validation
        num_workers=0
    )

    print("\n[INFO] DataLoader settings :")
    print(f"       → Batch size  : {BATCH_SIZE}")
    print(f"       → Train batchs: {len(train_loader)}")
    print(f"       → Val batchs  : {len(val_loader)}")

    return train_loader, val_loader


def build_model(num_classes):

    print("\n[INFO] Construction du modèle ResNet18...")
    print("       → Transfer Learning depuis ImageNet")
    print(f"       → Nombre de classes : {num_classes}")
    print(f"       → Device : {DEVICE}")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.fc.in_features   # = 512 pour ResNet18
    model.fc = nn.Linear(in_features, num_classes)
    model = model.to(DEVICE)

    # ── Afficher les statistiques ──
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    frozen_params = total_params - trainable_params

    print("\n[INFO] Paramètres du modèle :")
    print(f"       → Total          : {total_params:>12,}")
    print(f"       → Gelés (Conv)   : {frozen_params:>12,}  ← inchangés")
    print(f"       → Entraînables   : {trainable_params:>12,}  ← seulement FC")

    return model


def train_model(model, train_loader, val_loader, num_classes):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=7, gamma=0.1
    )
    stats = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
    }

    best_val_acc = 0.0
    best_model_wts = None

    print("\n[INFO] Début de l'entraînement...")
    print(f"       → Epochs     : {EPOCHS}")
    print(f"       → Batch size : {BATCH_SIZE}")
    print(f"       → LR initial : {LEARNING_RATE}")
    print(f"       → Device     : {DEVICE}")
    print()
    header = f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12}"
    header += f" {'Val Loss':<12} {'Val Acc':<12}"
    print(header)
    print("-" * 56)

    for epoch in range(1, EPOCHS + 1):

        # ════════════════════════════════════════════
        #  PHASE D'ENTRAÎNEMENT
        # ════════════════════════════════════════════
        model.train()   # mode entraînement
        # active Dropout et BatchNorm

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            # Envoyer sur GPU/CPU
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # ── Métriques ──
            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        # ── Calculer les métriques de l'epoch ──
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total * 100
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total * 100

        # Sauvegarder dans l'historique
        stats['train_loss'].append(epoch_train_loss)
        stats['train_accuracy'].append(epoch_train_acc)
        stats['val_loss'].append(epoch_val_loss)
        stats['val_accuracy'].append(epoch_val_acc)

        # ── Sauvegarder les meilleurs poids ──
        # On garde le modèle avec la meilleure précision sur val
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_wts = {k: v.clone()
                              for k, v in model.state_dict().items()}

        # ── Afficher les métriques ──
        print(f"{epoch:<8} "
              f"{epoch_train_loss:<12.4f} "
              f"{epoch_train_acc:<12.1f} "
              f"{epoch_val_loss:<12.4f} "
              f"{epoch_val_acc:<12.1f}")

        # ── Mettre à jour le learning rate ──
        scheduler.step()

    # ── Restaurer les meilleurs poids ──
    print(f"\n[INFO] Meilleure précision val : {best_val_acc:.1f}%")
    model.load_state_dict(best_model_wts)

    return model, stats


def save_to_zip(model, classes, stats, label_to_idx):

    print(f"\n[INFO] Sauvegarde dans {OUTPUT_ZIP}...")
    torch.save(model.state_dict(), MODEL_FILE)
    print(f"       → {MODEL_FILE} sauvegardé")
    classes_data = {
        'classes': classes,
        'label_to_idx': label_to_idx,
        'num_classes': len(classes)
    }
    with open(CLASSES_FILE, 'w') as f:
        json.dump(classes_data, f, indent=2)
    print(f"       → {CLASSES_FILE} sauvegardé")

    # ── C : sauvegarder les stats d'entraînement ──
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"       → {STATS_FILE} sauvegardé")

    # ── D + E : créer le .zip et ajouter les fichiers ──
    # zipfile.ZipFile ouvre un fichier .zip en écriture
    # ZIP_DEFLATED = compression activée
    with zipfile.ZipFile(OUTPUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(MODEL_FILE)    # ajoute model.pth
        zf.write(CLASSES_FILE)  # ajoute classes.json
        zf.write(STATS_FILE)    # ajoute training_stats.json

        # ── Ajouter les images augmentées dans le .zip ──
        # Le sujet demande que le .zip contienne
        # les images augmentées utilisées pour l'entraînement
        aug_count = 0
        if os.path.exists(AUGMENTED_DIR):
            for root, dirs, files in os.walk(AUGMENTED_DIR):
                for filename in files:
                    if filename.lower().endswith(
                            ('.jpg', '.jpeg', '.png')):
                        file_path = os.path.join(root, filename)
                        arcname = os.path.relpath(file_path, '.')
                        zf.write(file_path, arcname)
                        aug_count += 1

    # ── F : supprimer les fichiers temporaires ──
    os.remove(MODEL_FILE)
    os.remove(CLASSES_FILE)
    os.remove(STATS_FILE)

    # Afficher la taille du .zip
    zip_size = os.path.getsize(OUTPUT_ZIP) / (1024 * 1024)
    print(f"\n[DONE] {OUTPUT_ZIP} créé ({zip_size:.1f} MB)")
    print("       Contenu :")
    print(f"       → {MODEL_FILE}             (poids du modèle)")
    print(f"       → {CLASSES_FILE}          (liste des maladies)")
    print(f"       → {STATS_FILE}  (historique entraînement)")
    aug_info = f"       → {AUGMENTED_DIR}/  ({aug_count} images augmentées)"
    print(aug_info)
    print("\n[INFO] Pour predict.py :")
    print("       python predict.py ./images/Apple/Apple_healthy/image.JPG")


# ============================================================
#  TEST
# ============================================================

if __name__ == '__main__':

    SOURCE_FOLDER = "/kaggle/input/datasets/oubeidhammad/images/images"

    # ── Étape 1 : Scan ──
    print("[INFO] Scan du dataset...\n")
    image_paths, classes, label_to_idx = scan_dataset(SOURCE_FOLDER)

    print(f"[INFO] {len(classes)} classes trouvées :")
    for label, idx in label_to_idx.items():
        count = sum(1 for _, l in image_paths if l == label)
        print(f"       {idx} → {label} : {count} images")
    print(f"\n[INFO] Total : {len(image_paths)} images")

    # ── Étape 2 : Augmentation ──
    all_paths = augment_images(image_paths, classes, AUGMENTED_DIR)

    print("\n[INFO] Vérification après augmentation :")
    for label in classes:
        count = sum(1 for _, l in all_paths if l == label)
        print(f"       → {label} : {count} images")
    print(f"\n[INFO] Total final : {len(all_paths)} images")

    # ── Étape 3 : Dataset et DataLoader ──
    train_loader, val_loader = create_dataloaders(all_paths, label_to_idx)

    # Vérifier un batch
    print("\n[INFO] Vérification d'un batch...")
    images_batch, labels_batch = next(iter(train_loader))
    print(f"       → Shape images : {images_batch.shape}")
    print(f"       → Shape labels : {labels_batch.shape}")
    print(f"       → Labels       : {labels_batch.tolist()[:5]}...")

    # ── Étape 4 : Modèle ResNet18 ──
    model = build_model(num_classes=len(classes))

    # Vérifier la dernière couche FC
    print(f"\n[INFO] Couche FC : {model.fc}")

    # Test forward pass
    print("\n[INFO] Test forward pass...")
    model.eval()
    with torch.no_grad():
        sample = images_batch.to(DEVICE)
        output = model(sample)
        print(f"       → Input  : {sample.shape}")
        print(f"       → Output : {output.shape}")
        print(f"         (batch=32, classes={len(classes)})")

    print("\n[INFO] Modele ResNet18 pret !")

    # ── Étape 5 : Entraînement ──
    model, stats = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=len(classes)
    )

    # Afficher le résumé final
    print("\n[INFO] Résumé de l'entraînement :")
    best = max(stats["val_accuracy"])
    print(f"       → Meilleure val accuracy : {best:.1f}%")
    last = stats["train_accuracy"][-1]
    print(f"       → Dernière train accuracy : {last:.1f}%")
    print(f"       → Epochs complétés : {EPOCHS}")

    # ── Étape 6 : Sauvegarde dans .zip ──
    save_to_zip(
        model=model,
        classes=classes,
        stats=stats,
        label_to_idx=label_to_idx
    )
