import os
import matplotlib.pyplot as plt
import sys
import json

def count_images(path):
    data = {}
    
    for plant_folder in os.listdir(path):              # Apple, Grape...
        plant_path = os.path.join(path, plant_folder)
        
        if os.path.isdir(plant_path):
            data[plant_folder] = {}
            
            for disease_folder in os.listdir(plant_path):   # Apple_healthy...
                disease_path = os.path.join(plant_path, disease_folder)
                
                if os.path.isdir(disease_path):
                    count = len([                            # compter les images
                        f for f in os.listdir(disease_path)
                        if f.endswith(('.jpg', '.JPG', '.png', '.PNG'))
                    ])
                    data[plant_folder][disease_folder] = count
    
    return data


def plot_charts(plant, diseases):
    labels = list(diseases.keys())       # noms des maladies
    values = list(diseases.values())     # nombre d'images

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{plant} class distribution")

    # Pie chart
    ax1.pie(values, labels=labels, autopct='%1.1f%%')

    # Bar chart
    ax2.bar(labels, values, color=['blue', 'red', 'green', 'purple'])
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=15)

    plt.tight_layout()
    plt.show()


def main():
    path = sys.argv[1]                   # ./images
    data = count_images(path)
    
    for plant, diseases in data.items():
        print(f"\n{plant}:")
        for disease, count in diseases.items():
            print(f"  {disease}: {count} images")
        plot_charts(plant, diseases)
    with open("distribution.json", "w") as f:
        json.dump(data, f, indent=4)

    print(" Résultats sauvegardés dans distribution.json")


if __name__ == "__main__":
    main()