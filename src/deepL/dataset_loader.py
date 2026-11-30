import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


class CarlaLaneDataset(Dataset):
    def __init__(self, rgb_dir, sem_dir, augment=False):
        self.rgb_dir = rgb_dir
        self.sem_dir = sem_dir
        self.augment = augment
        self.images = sorted(os.listdir(rgb_dir))

    def __len__(self):
        return len(self.images)

    def _aplicar_augmentation(self, img_rgb, mask_binaria):
        # 1. Volteo horizontal sincronizado (duplica variedad geométrica)
        if random.random() < 0.5:
            img_rgb = cv2.flip(img_rgb, 1)
            mask_binaria = cv2.flip(mask_binaria, 1)

        img_f = img_rgb.astype(np.float32)

        # 2. Variación aleatoria de contraste y brillo
        if random.random() < 0.8:
            alpha = random.uniform(0.65, 1.35)
            beta = random.uniform(-35.0, 35.0)
            img_f = img_f * alpha + beta

        # 3. Corrección gamma (simula días nublados o mayor exposición)
        if random.random() < 0.5:
            gamma = random.uniform(0.7, 1.5)
            img_f = np.clip(img_f, 0, 255) / 255.0
            img_f = (img_f ** gamma) * 255.0

        # 4. Reflejo especular sintético en la calzada (simula brillos de lluvia)
        if random.random() < 0.45:
            h, w = img_f.shape[:2]
            capa_brillo = np.zeros((h, w), dtype=np.float32)
            cx = random.randint(int(w * 0.15), int(w * 0.85))
            cy = random.randint(int(h * 0.55), int(h * 0.92))
            rx = random.randint(int(w * 0.10), int(w * 0.28))
            ry = random.randint(int(h * 0.05), int(h * 0.14))
            cv2.ellipse(capa_brillo, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
            capa_brillo = cv2.GaussianBlur(capa_brillo, (51, 51), 0)
            intensidad = random.uniform(45.0, 110.0)
            img_f += capa_brillo[:, :, None] * intensidad

        img_rgb = np.clip(img_f, 0, 255).astype(np.uint8)

        # 5. Ligero desenfoque gaussiano (simula lluvia/movimiento)
        if random.random() < 0.3:
            img_rgb = cv2.GaussianBlur(img_rgb, (3, 3), 0)

        return img_rgb, mask_binaria

    def __getitem__(self, idx):
        img_name = self.images[idx]

        rgb_path = os.path.join(self.rgb_dir, img_name)
        img_rgb = cv2.imread(rgb_path)
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)

        sem_path = os.path.join(self.sem_dir, img_name)
        img_sem = cv2.imread(sem_path)
        img_sem_rgb = cv2.cvtColor(img_sem, cv2.COLOR_BGR2RGB)

        rango_bajo = np.array([150, 230, 45])
        rango_alto = np.array([160, 240, 55])
        mask_aislada = cv2.inRange(img_sem_rgb, rango_bajo, rango_alto)
        mask_binaria = (mask_aislada > 0).astype(np.float32)

        if self.augment:
            img_rgb, mask_binaria = self._aplicar_augmentation(img_rgb, mask_binaria)

        img_tensor = torch.from_numpy(img_rgb.transpose((2, 0, 1))).float() / 255.0
        mask_tensor = torch.from_numpy(mask_binaria).unsqueeze(0)

        return img_tensor, mask_tensor


def main():
    dataset = CarlaLaneDataset(rgb_dir='dataset/rgb', sem_dir='dataset/semantic', augment=True)
    print(f"Total de imágenes en el dataset: {len(dataset)}")

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    imagenes_batch, mascaras_batch = next(iter(dataloader))

    img_vista = imagenes_batch[0].numpy().transpose((1, 2, 0))
    mask_vista = mascaras_batch[0].numpy().squeeze()

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(img_vista)
    ax[0].set_title("Tensor RGB con Augmentation")
    ax[0].axis('off')

    ax[1].imshow(mask_vista, cmap='gray')
    ax[1].set_title("Tensor Binario (0 y 1)")
    ax[1].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()