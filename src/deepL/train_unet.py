import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset_loader import CarlaLaneDataset
from unet_model import UNet


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Iniciando entrenamiento U-Net Casera (FP16, batch=1, accum=4) en: {device}")

    dataset = CarlaLaneDataset(rgb_dir='dataset/rgb', sem_dir='dataset/semantic')
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    accum_steps = 4  # Batch efectivo = 4
    print(f"Total de lotes (batches) por época: {len(dataloader)}")

    model = UNet(n_channels=3, n_classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    if device.type == 'cuda':
        torch.cuda.empty_cache()

    num_epochs = 5

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (imagenes, mascaras) in enumerate(dataloader):
            imagenes = imagenes.to(device)
            mascaras = mascaras.to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                predicciones = model(imagenes)
                loss = criterion(predicciones, mascaras) / accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_real = loss.item() * accum_steps
            epoch_loss += loss_real

            if (batch_idx + 1) % 250 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] - Batch [{batch_idx+1}/{len(dataloader)}] - Loss: {loss_real:.4f}")

        loss_media = epoch_loss / len(dataloader)
        print(f"===> Fin de Epoch [{epoch+1}/{num_epochs}] - Loss Media: {loss_media:.4f}")

    os.makedirs('saved_models', exist_ok=True)
    ruta_guardado = 'saved_models/unet_carla_carriles.pth'
    torch.save(model.state_dict(), ruta_guardado)
    print(f"\nEntrenamiento finalizado. Modelo guardado en: {ruta_guardado}")


if __name__ == '__main__':
    train()
