import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from dataset_loader import CarlaLaneDataset
from unet_model import UNet

ROI_TOP_RATIO = 0.30  # Descarta el 30% superior (cielo/árboles) -> conserva y=180..600


def recortar_y_escalar(imagenes, mascaras, size_hw=(256, 512)):
    h = imagenes.shape[2]
    y_start = int(h * ROI_TOP_RATIO)
    img_roi = imagenes[:, :, y_start:, :]
    mask_roi = mascaras[:, :, y_start:, :]

    img_out = F.interpolate(img_roi, size=size_hw, mode='bilinear', align_corners=False)
    mask_out = F.interpolate(mask_roi, size=size_hw, mode='nearest')
    return img_out, mask_out


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Iniciando entrenamiento U-Net Casera (FP16 + ROI 30% 512x256) en: {device}")

    dataset_train_full = CarlaLaneDataset(rgb_dir='dataset/rgb', sem_dir='dataset/semantic', augment=True)
    dataset_val_full = CarlaLaneDataset(rgb_dir='dataset/rgb', sem_dir='dataset/semantic', augment=False)

    total = len(dataset_train_full)
    n_val = max(1, int(total * 0.15))
    n_train = total - n_val

    generador = torch.Generator().manual_seed(42)
    indices = torch.randperm(total, generator=generador).tolist()
    train_subset = Subset(dataset_train_full, indices[:n_train])
    val_subset = Subset(dataset_val_full, indices[n_train:])

    train_loader = DataLoader(train_subset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=2, shuffle=False)
    accum_steps = 2  # Batch efectivo = 4
    print(f"Split -> Train: {n_train} imágenes | Val: {n_val} imágenes")

    model = UNet(n_channels=3, n_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    num_epochs = 25
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    if device.type == 'cuda':
        torch.cuda.empty_cache()

    os.makedirs('saved_models', exist_ok=True)
    ruta_guardado = 'saved_models/unet_casera_roi30.pth'
    mejor_val_iou = 0.0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (imagenes, mascaras) in enumerate(train_loader):
            imagenes = imagenes.to(device)
            mascaras = mascaras.to(device)
            imagenes, mascaras = recortar_y_escalar(imagenes, mascaras, size_hw=(256, 512))

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                predicciones = model(imagenes)
                loss = criterion(predicciones, mascaras) / accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item() * accum_steps

        scheduler.step()

        model.eval()
        interseccion_total = 0.0
        union_total = 0.0
        with torch.no_grad():
            for imagenes, mascaras in val_loader:
                imagenes = imagenes.to(device)
                mascaras = mascaras.to(device)
                imagenes, mascaras = recortar_y_escalar(imagenes, mascaras, size_hw=(256, 512))

                preds_bin = (torch.sigmoid(model(imagenes)) > 0.5).float()
                interseccion_total += (preds_bin * mascaras).sum().item()
                union_total += ((preds_bin + mascaras) > 0).float().sum().item()

        val_iou = interseccion_total / (union_total + 1e-6)
        loss_media = train_loss / len(train_loader)

        marca = ""
        if val_iou > mejor_val_iou:
            mejor_val_iou = val_iou
            torch.save(model.state_dict(), ruta_guardado)
            marca = " [Guardado mejor modelo]"

        print(f"Época [{epoch+1:02d}/{num_epochs:02d}] - Train Loss: {loss_media:.4f} | Val IoU: {val_iou:.4f}{marca}")

    print(f"\nEntrenamiento finalizado. Mejor Val IoU: {mejor_val_iou:.4f} -> {ruta_guardado}")


if __name__ == '__main__':
    train()
