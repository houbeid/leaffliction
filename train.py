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

# Nombre d'images augmentées par image originale
NUM_AUGMENT = 5
AUGMENTED_DIR = "augmented"

# ── Dataset et DataLoader settings ──
IMAGE_SIZE = 224    # taille d'entrée de ResNet
BATCH_SIZE = 32     # nombre d'images par batch
TRAIN_SPLIT = 0.8    # 80% train, 20% validation

# ── Modèle settings ──
# DEVICE : utilise le GPU si disponible, sinon CPU
# cuda = GPU NVIDIA
# cpu  = processeur normal
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Entraînement settings ──
EPOCHS = 20      # nombre de passes sur tout le dataset
LEARNING_RATE = 0.001   # vitesse d'apprentissage

# ── Sauvegarde settings ──
OUTPUT_ZIP = "model.zip"
MODEL_FILE = "model.pth"
CLASSES_FILE = "classes.json"
STATS_FILE = "training_stats.json"


# ============================================================
#  SCAN DATASET
# ============================================================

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

    image_paths = []   # liste de (chemin, label)
    classes = set()  # ensemble des classes trouvées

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

    # Convertir en liste triée
    classes = sorted(list(classes))

    # ── Créer le mapping label → index ──
    # Le modèle ne comprend pas les strings
    # Il faut convertir les labels en nombres :
    # 'Apple_healthy'   → 0
    # 'Apple_Black_rot' → 1
    # 'Apple_rust'      → 2
    # ...
    label_to_idx = {label: idx for idx, label in enumerate(classes)}

    return image_paths, classes, label_to_idx


# ============================================================
#  AUGMENTATION
# ============================================================

def augment_images(image_paths, classes, augmented_dir):
    """
    Crée des versions augmentées de chaque image.

    Pourquoi augmenter ?
    12 000 images c'est peu pour un CNN.
    On crée des variantes artificielles pour que le modèle
    apprenne à reconnaître les maladies peu importe :
    → l'orientation de la feuille
    → la luminosité de la photo
    → le contraste de la caméra

    Les 5 transformations appliquées :
      1. Flip horizontal  → miroir gauche/droite
      2. Flip vertical    → miroir haut/bas
      3. Rotation 90°     → tourne d'un quart de tour
      4. Luminosité       → simule différents éclairages
      5. Rotation 45°     → tourne légèrement

    Résultat :
      12 000 images originales
      × 5 augmentations
      = 60 000 nouvelles images
      + 12 000 originales
      = 72 000 images au total

    Input :
      image_paths   : liste de (chemin, label)
      classes       : liste des classes
      augmented_dir : dossier où sauvegarder

    Output :
      all_paths : liste de (chemin, label)
                  contient originales + augmentées
    """
    print("\n[INFO] Augmentation des images...")
    print(f"       → {NUM_AUGMENT} images augmentées par originale")

    for cls in classes:
        os.makedirs(os.path.join(augmented_dir, cls), exist_ok=True)

    # ── Définir les 5 transformations ──
    # Chaque transformation = une façon différente de modifier l'image
    augment_list = [

        # 1. Flip horizontal — miroir gauche/droite
        # Simule une feuille photographiée de l'autre côté
        transforms.RandomHorizontalFlip(p=1.0),

        # 2. Flip vertical — miroir haut/bas
        # Simule une feuille à l'envers
        transforms.RandomVerticalFlip(p=1.0),

        # 3. Rotation 90°
        # Simule une photo prise avec la caméra tournée
        transforms.RandomRotation(degrees=(90, 90)),

        # 4. Luminosité + Contraste
        # Simule différentes conditions d'éclairage
        # brightness=0.4 → luminosité peut varier de ±40%
        # contrast=0.4   → contraste peut varier de ±40%
        transforms.ColorJitter(brightness=0.4, contrast=0.4),

        # 5. Rotation 45° + flip horizontal
        # Combinaison de deux transformations
        transforms.Compose([
            transforms.RandomRotation(degrees=45),
            transforms.RandomHorizontalFlip(p=1.0),
        ]),
    ]

    # On commence avec les images originales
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

                # Construire le nom du fichier augmenté
                # Ex: "image1_aug0.jpg"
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


# ============================================================
#  DATASET ET DATALOADER
# ============================================================

class LeafDataset(Dataset):
    """
    Dataset PyTorch pour les images de feuilles.

    Un Dataset dit à PyTorch comment charger UNE image :
      __len__()     → combien d'images au total ?
      __getitem__() → charge l'image i et retourne (tensor, label_index)

    Le pipeline de transformation :
      1. Resize 224×224  → taille d'entrée de ResNet
      2. ToTensor        → convertit PIL Image en tensor
                           valeurs 0→255 deviennent 0.0→1.0
                           shape (H,W,C) devient (C,H,W)
      3. Normalize       → normalise avec les stats ImageNet
                           ResNet a été entraîné avec ces valeurs
                           on utilise les mêmes pour le transfer learning

    Pourquoi normaliser avec les stats ImageNet ?
      ResNet a appris sur des millions d'images normalisées
      avec mean=[0.485, 0.456, 0.406] et std=[0.229, 0.224, 0.225]
      Si on lui donne des images avec une normalisation différente
      les features extraites seront incorrectes
      → on utilise les mêmes stats pour que ResNet fonctionne bien

    label_to_idx convertit les labels en nombres :
      "Apple_healthy"   → 0
      "Apple_Black_rot" → 1
      ...
    """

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
        """
        Retourne le nombre total d'images.
        PyTorch appelle cette méthode pour savoir
        combien de fois itérer.
        """
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        Charge UNE image et retourne (tensor, label_index).
        PyTorch appelle cette méthode automatiquement
        pour chaque image dans le DataLoader.

        idx : index de l'image à charger (0 → len-1)
        """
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
    """
    Divise les données en train/val et crée les DataLoaders.

    Pourquoi diviser en train et validation ?
      Train set   : le modèle apprend sur ces images
      Val set     : on vérifie si le modèle généralise bien
                    sur des images qu'il n'a jamais vues
      → évite l'overfitting (apprendre par cœur sans comprendre)

    Pourquoi mélanger (shuffle) ?
      Sans shuffle : le modèle voit d'abord toutes les images
                     Apple_healthy, puis Apple_Black_rot...
                     → il se souvient de l'ordre, pas des patterns
      Avec shuffle : ordre aléatoire à chaque epoch
                     → le modèle apprend vraiment les features

    Le DataLoader regroupe les images en batches :
      BATCH_SIZE=32 → envoie 32 images en même temps au modèle
      → plus efficace que image par image
      → le GPU traite 32 images en parallèle

    Input :
      all_paths    : liste de (chemin, label)
      label_to_idx : dict {label: index}

    Output :
      train_loader : DataLoader pour l'entraînement
      val_loader   : DataLoader pour la validation
    """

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


# ============================================================
#  MODÈLE RESNET18
# ============================================================

def build_model(num_classes):
    """
    Construit ResNet18 avec Transfer Learning.

    Qu'est-ce que ResNet18 ?
      ResNet18 = Residual Network avec 18 couches Conv
      Pré-entraîné sur ImageNet (1 million d'images, 1000 classes)
      Il sait déjà détecter : bords, textures, formes, objets...

    Transfer Learning — comment ça marche :
      1. On charge ResNet18 pré-entraîné
         → ses filtres Conv sont déjà optimisés
         → ils savent extraire des features visuelles

      2. On GÈLE toutes les couches Conv
         requires_grad = False
         → le backpropagation calcule le gradient
           mais l'optimizer ne met pas à jour ces couches
         → on garde les features déjà apprises sur ImageNet

      3. On remplace la dernière couche FC
         Original  : Linear(512 → 1000)  (1000 classes ImageNet)
         Nouveau   : Linear(512 → 8)     (nos 8 maladies)
         → cette couche est libre (requires_grad = True)
         → c'est la SEULE couche qu'on entraîne

    Pourquoi ResNet18 et pas ResNet50 ?
      ResNet18 : 11 millions de paramètres, rapide
      ResNet50 : 25 millions de paramètres, plus lent
      Avec 12 000 images → ResNet18 est suffisant
      ResNet50 risquerait l'overfitting

    Input :
      num_classes : nombre de maladies (8 dans notre cas)

    Output :
      model : ResNet18 prêt pour l'entraînement
    """

    print("\n[INFO] Construction du modèle ResNet18...")
    print("       → Transfer Learning depuis ImageNet")
    print(f"       → Nombre de classes : {num_classes}")
    print(f"       → Device : {DEVICE}")

    # ── 1. Charger ResNet18 pré-entraîné ──
    # weights=IMAGENET1K_V1 : charge les poids entraînés sur ImageNet
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # ── 2. Geler toutes les couches Conv ──
    # requires_grad = False → pas de mise à jour pendant backward
    for param in model.parameters():
        param.requires_grad = False

    # ── 3. Remplacer la dernière couche FC ──
    # model.fc = dernière couche fully connected de ResNet18
    # in_features = 512 (taille du vecteur après GlobalAvgPool)
    in_features = model.fc.in_features   # = 512 pour ResNet18
    model.fc = nn.Linear(in_features, num_classes)
    # nn.Linear initialise automatiquement les poids aléatoirement
    # requires_grad = True par défaut → sera entraîné

    # ── Envoyer le modèle sur GPU ou CPU ──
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


# ============================================================
#  BOUCLE D'ENTRAÎNEMENT
# ============================================================

def train_model(model, train_loader, val_loader, num_classes):
    """
    Entraîne le modèle avec forward et backward passes.

    Pour chaque epoch :
      Pour chaque batch de BATCH_SIZE images :

        FORWARD PASS :
          images → model → predictions (logits)
          logits = scores bruts avant softmax
          shape  : (BATCH_SIZE, num_classes)

        CALCUL DE LA LOSS :
          CrossEntropyLoss compare predictions vs labels réels
          Loss élevée  → modèle s'est trompé
          Loss faible  → modèle a bien prédit

        BACKWARD PASS :
          loss.backward() calcule les gradients
          → pour chaque poids : de combien faut-il le changer ?

        MISE À JOUR :
          optimizer.step() met à jour SEULEMENT la couche FC
          → les Conv restent gelés

      Après chaque epoch :
        → évaluer sur le val set (sans backward)
        → afficher loss et accuracy

    Paramètres utilisés :
      CrossEntropyLoss : loss standard pour classification
                         combine softmax + log + negative likelihood
      Adam optimizer   : ajuste automatiquement le learning rate
                         plus efficace que SGD classique
      StepLR scheduler : réduit le learning rate tous les 7 epochs
                         évite de "sauter" par-dessus le minimum

    Input :
      model        : ResNet18 avec FC entraînable
      train_loader : DataLoader du train set
      val_loader   : DataLoader du val set
      num_classes  : nombre de maladies (8)

    Output :
      model : modèle entraîné avec les meilleurs poids
      stats : historique loss/accuracy par epoch
    """

    # ── Loss function ──
    # CrossEntropyLoss :
    # 1. applique softmax sur les logits → probabilités
    # 2. calcule -log(probabilité de la bonne classe)
    # Ex : prédiction [0.8, 0.1, 0.1] label=0 → loss = -log(0.8) = 0.22
    # Ex : prédiction [0.2, 0.7, 0.1] label=0 → loss = -log(0.2) = 1.61
    criterion = nn.CrossEntropyLoss()

    # ── Optimizer ──
    # Adam : met à jour seulement les paramètres avec requires_grad=True
    # filter(...) garde seulement les paramètres entraînables (FC)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    # ── Learning Rate Scheduler ──
    # Réduit le LR de 10x tous les 7 epochs
    # epoch  1-7  : lr = 0.001
    # epoch  8-14 : lr = 0.0001
    # epoch 15-20 : lr = 0.00001
    # → évite de "sauter" par-dessus le minimum de la loss
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=7, gamma=0.1
    )

    # ── Historique des métriques ──
    stats = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
    }

    best_val_acc = 0.0
    best_model_wts = None   # sauvegarde les meilleurs poids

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

            # ── Remettre les gradients à zéro ──
            # Si on ne fait pas ça, les gradients s'accumulent
            # d'un batch à l'autre → mise à jour incorrecte
            optimizer.zero_grad()

            # ── FORWARD PASS ──
            # images → toutes les couches Conv → FC → logits
            # shape outputs : (BATCH_SIZE, num_classes)
            outputs = model(images)

            # ── CALCUL DE LA LOSS ──
            # compare les logits avec les labels réels
            loss = criterion(outputs, labels)

            # ── BACKWARD PASS ──
            # calcule le gradient de chaque paramètre
            # par rapport à la loss
            loss.backward()

            # ── MISE À JOUR DES POIDS ──
            # seulement les paramètres avec requires_grad=True
            # = seulement la couche FC
            optimizer.step()

            # ── Métriques ──
            train_loss += loss.item() * images.size(0)
            # torch.max(outputs, 1) retourne (valeur_max, index_max)
            # l'index_max = la classe prédite
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)

        # ════════════════════════════════════════════
        #  PHASE DE VALIDATION
        # ════════════════════════════════════════════
        model.eval()   # mode évaluation
        # désactive Dropout et BatchNorm

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        # torch.no_grad() : ne calcule pas les gradients
        # → plus rapide et économise la mémoire
        # → pas besoin de backward sur la validation
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                # FORWARD PASS seulement (pas de backward)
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


# ============================================================
#  SAUVEGARDE DANS .ZIP
# ============================================================

def save_to_zip(model, classes, stats, label_to_idx):
    """
    Sauvegarde le modèle entraîné + métadonnées dans un .zip

    Pourquoi un .zip ?
      → Le sujet demande explicitement un .zip
      → Un seul fichier contient tout
      → predict.py lit directement depuis ce .zip
      → Utilisé pour calculer le SHA1 (signature.txt)

    Contenu du .zip :
      model.pth            ← poids du modèle (résultat entraînement)
      classes.json         ← liste des 8 maladies + mapping index
      training_stats.json  ← historique loss/accuracy par epoch

    Process :
      A. Sauvegarder model.pth  → torch.save(model.state_dict())
      B. Sauvegarder classes.json → json.dump(classes + label_to_idx)
      C. Sauvegarder training_stats.json → json.dump(stats)
      D. Créer le .zip → zipfile.ZipFile
      E. Ajouter les 3 fichiers dans le .zip
      F. Supprimer les fichiers temporaires

    Input :
      model        : modèle entraîné
      classes      : liste des classes ['Apple_healthy', ...]
      stats        : historique {'train_loss': [...], ...}
      label_to_idx : {'Apple_healthy': 0, ...}
    """

    print(f"\n[INFO] Sauvegarde dans {OUTPUT_ZIP}...")

    # ── A : sauvegarder les poids du modèle ──
    # model.state_dict() retourne un dictionnaire
    # avec tous les poids du modèle :
    # {'fc.weight': tensor(...), 'fc.bias': tensor(...), ...}
    # torch.save() le sérialise dans un fichier binaire
    torch.save(model.state_dict(), MODEL_FILE)
    print(f"       → {MODEL_FILE} sauvegardé")

    # ── B : sauvegarder les classes ──
    # predict.py a besoin de savoir que :
    # index 0 = Apple_Black_rot
    # index 1 = Apple_healthy ...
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