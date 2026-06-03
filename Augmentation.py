import os
import sys
import json
import numpy as np
from PIL import Image


# ─── Transformations ───────────────────────────────────────

def flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def rotate(img):
    return img.rotate(45)

def skew(img):
    w, h = img.size
    return img.transform((w, h), Image.AFFINE,
                         (1, 0.3, -0.3 * h / 2, 0, 1, 0))

def shear(img):
    w, h = img.size
    return img.transform((w, h), Image.AFFINE,
                         (1, 0, 0, 0.3, 1, -0.3 * h / 2))

def crop(img):
    w, h = img.size
    return img.crop((w*0.1, h*0.1, w*0.9, h*0.9)).resize((w, h))

def distortion(img):
    arr = np.array(img)
    for i in range(arr.shape[0]):
        offset = int(10 * np.sin(2 * np.pi * i / 60))
        arr[i] = np.roll(arr[i], offset, axis=0)
    return Image.fromarray(arr)

TRANSFORMATIONS = {
    "Flip"       : flip,
    "Rotate"     : rotate,
    "Skew"       : skew,
    "Shear"      : shear,
    "Crop"       : crop,
    "Distortion" : distortion,
}


# ─── Augmenter un dossier ──────────────────────────────────

def augment_folder(folder_path, target):
    # récupérer uniquement les images originales
    images = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        and not any(t in f for t in TRANSFORMATIONS.keys())
    ]

    current       = len(os.listdir(folder_path))
    transform_list = list(TRANSFORMATIONS.items())
    idx           = 0

    while current < target:
        img_name                     = images[idx % len(images)]
        transform_name, transform_fn = transform_list[idx % len(transform_list)]

        img_path     = os.path.join(folder_path, img_name)
        name, ext    = os.path.splitext(img_name)
        new_filename = f"{name}_{transform_name}{ext}"
        new_path     = os.path.join(folder_path, new_filename)

        if not os.path.exists(new_path):
            img     = Image.open(img_path)
            new_img = transform_fn(img)
            new_img.save(new_path)
            current += 1
            print(f"   Créé : {new_filename}  ({current}/{target})")

        idx += 1


# ─── Main ───────────────────────────────────────────────────

def main():
    if len(sys.argv) != 3:
        print("Usage: python Augmentation.py ./images distribution.json")
        sys.exit(1)

    images_path   = sys.argv[1]     # ./images
    json_path     = sys.argv[2]     # distribution.json

    # Étape 1 — lire le fichier JSON
    if not os.path.exists(json_path):
        print(f" Erreur: {json_path} n'existe pas")
        print("Lance d'abord Distribution.py pour générer ce fichier")
        sys.exit(1)

    with open(json_path, "r") as f:
        data = json.load(f)

    print(f" Résultats chargés depuis {json_path}\n")

    # Étape 2 — afficher le bilan
    print(" Bilan avant augmentation :")
    for plant, diseases in data.items():
        print(f"\n {plant}:")
        for disease, count in diseases.items():
            print(f"  {disease}: {count} images")

    # Étape 3 — augmenter les catégories qui manquent
    print("\n Augmentation en cours...\n")
    for plant, diseases in data.items():
        target = max(diseases.values())     # MAX = cible
        print(f"\n {plant} — cible : {target} images")

        for disease, count in diseases.items():
            disease_path = os.path.join(images_path, plant, disease)

            if count < target:
                print(f"\n    {disease}: {count} → {target}")
                augment_folder(disease_path, target)
            else:
                print(f"   {disease}: {count} — déjà équilibré")

    print("\n Augmentation terminée ! Dataset équilibré.")


if __name__ == "__main__":
    main()