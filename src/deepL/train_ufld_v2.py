import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import csv
import json
import math
import time
import random
import types
import argparse
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_UFLD2 = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection-v2')
sys.path.insert(0, DIR_UFLD2)

# Evitar dependencias opcionales de DALI/pathspec/tensorboard al importar utils.common
dali_stub = types.ModuleType('data.dali_data')
dali_stub.TrainCollect = None
sys.modules['data.dali_data'] = dali_stub

try:
    import pathspec  # noqa: F401
except ImportError:
    sys.modules['pathspec'] = types.ModuleType('pathspec')

try:
    import tensorboard  # noqa: F401
except ImportError:
    tb_stub = types.ModuleType('torch.utils.tensorboard')
    tb_stub.SummaryWriter = object
    sys.modules['torch.utils.tensorboard'] = tb_stub

from utils.config import Config
from utils.common import get_model, inference_culane_tusimple, calc_loss
from utils.factory import get_loss_dict, get_metric_dict
from utils.metrics import update_metrics, reset_metrics


class DummyLogger:
    def add_scalar(self, *args, **kwargs):
        pass


def fijar_semilla(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cargar_y_dividir_muestras(data_root, val_ratio=0.20, block_size=50):
    with open(os.path.join(data_root, 'train_gt.txt'), 'r', encoding='utf-8') as f:
        raw_samples = [line.strip().split()[0].lstrip('/') for line in f if line.strip()]

    with open(os.path.join(data_root, 'tusimple_anno_cache.json'), 'r', encoding='utf-8') as f:
        cache = json.load(f)

    valid_samples = sorted(set(s for s in raw_samples if s in cache))
    stride = max(2, int(round(1.0 / val_ratio)))

    train_samples, val_samples = [], []
    for i, s in enumerate(valid_samples):
        block_idx = i // block_size
        if block_idx % stride == (stride - 1):
            val_samples.append(s)
        else:
            train_samples.append(s)

    if not val_samples and len(valid_samples) > 1:
        n_val = max(1, int(len(valid_samples) * val_ratio))
        train_samples, val_samples = valid_samples[:-n_val], valid_samples[-n_val:]

    return train_samples, val_samples, cache


class CarlaUFLDv2Dataset(Dataset):
    def __init__(self, data_root, samples, cache, cfg, augment=True):
        self.data_root = data_root
        self.samples = samples
        self.cache = cache
        self.cfg = cfg
        self.augment = augment
        self.orig_w = 1280.0
        self.orig_h = 720.0

        self.interp_loc_row = cfg.row_anchor * self.orig_h
        self.interp_loc_col = cfg.col_anchor * self.orig_w

    def __len__(self):
        return len(self.samples)

    def _extend_row(self, coords):
        fitted = coords.copy()
        num_cls = coords.shape[1]
        axis = np.arange(num_cls)
        for j in range(coords.shape[0]):
            lane = coords[j]
            if lane[-1] > 0:
                continue
            valid = lane > 0
            n_pts = int(np.sum(valid))
            if n_pts < 6:
                continue
            p = np.polyfit(axis[valid][n_pts // 2:], lane[valid][n_pts // 2:], deg=1)
            start_pt = axis[valid][n_pts // 2]
            fitted[j, start_pt:] = np.polyval(p, np.arange(start_pt, num_cls))
        return fitted

    def __getitem__(self, idx):
        rel_path = self.samples[idx]
        img_bgr = cv2.imread(os.path.join(self.data_root, rel_path))
        points = np.array(self.cache[rel_path], dtype=np.float32)

        if self.augment:
            scale = random.uniform(0.9, 1.1)
            angle = random.uniform(-4.0, 4.0)
            dx = random.uniform(-80.0, 80.0)
            dy = random.uniform(-30.0, 30.0)

            M = cv2.getRotationMatrix2D((self.orig_w / 2.0, self.orig_h / 2.0), angle, scale)
            M[0, 2] += dx
            M[1, 2] += dy

            img_bgr = cv2.warpAffine(img_bgr, M, (int(self.orig_w), int(self.orig_h)), borderValue=(0, 0, 0))

            for j in range(4):
                valid = points[j, :, 0] >= 0
                if np.any(valid):
                    pts_h = np.hstack([points[j, valid, :], np.ones((np.sum(valid), 1), dtype=np.float32)])
                    points[j, valid, :] = pts_h @ M.T

            alpha = random.uniform(0.55, 1.45)
            beta = random.uniform(-40.0, 45.0)
            img_bgr = np.clip(img_bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        points_row = np.full((4, self.cfg.num_row), -99999.0, dtype=np.float32)
        points_col = np.full((4, self.cfg.num_col), -99999.0, dtype=np.float32)

        for j in range(4):
            xs = points[j, :, 0]
            ys = points[j, :, 1]
            valid = (xs >= 0) & (xs <= self.orig_w) & (ys >= 0) & (ys <= self.orig_h)
            if np.sum(valid) < 2:
                continue

            vx, vy = xs[valid], ys[valid]

            ord_y = np.argsort(vy)
            vy_s, vx_s = vy[ord_y], vx[ord_y]
            vy_u, idx_u = np.unique(vy_s, return_index=True)
            vx_u = vx_s[idx_u]
            if len(vy_u) >= 2:
                points_row[j] = np.interp(self.interp_loc_row, vy_u, vx_u, left=-99999.0, right=-99999.0)

            ord_x = np.argsort(vx)
            vx_s, vy_s = vx[ord_x], vy[ord_x]
            vx_u, idx_u = np.unique(vx_s, return_index=True)
            vy_u = vy_s[idx_u]
            if len(vx_u) >= 2:
                points_col[j] = np.interp(self.interp_loc_col, vx_u, vy_u, left=-99999.0, right=-99999.0)

        points_row_ext = self._extend_row(points_row).T
        points_col_t = points_col.T

        labels_row = np.floor(points_row_ext / self.orig_w * (self.cfg.num_cell_row - 1)).astype(np.int64)
        invalid_r = (points_row_ext < 0) | (points_row_ext > self.orig_w) | (labels_row < 0) | (labels_row >= self.cfg.num_cell_row)
        labels_row[invalid_r] = -1

        labels_col = np.floor(points_col_t / self.orig_h * (self.cfg.num_cell_col - 1)).astype(np.int64)
        invalid_c = (points_col_t < 0) | (points_col_t > self.orig_h) | (labels_col < 0) | (labels_col >= self.cfg.num_cell_col)
        labels_col[invalid_c] = -1

        labels_row_float = points_row_ext / self.orig_w
        labels_row_float[invalid_r] = -1.0

        labels_col_float = points_col_t / self.orig_h
        labels_col_float[invalid_c] = -1.0

        resize_h = int(self.cfg.train_height / self.cfg.crop_ratio)
        img_res = cv2.resize(img_bgr, (self.cfg.train_width, resize_h))
        img_crop = img_res[resize_h - self.cfg.train_height:, :, :]
        img_rgb = cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_rgb - mean) / std
        img_tensor = torch.from_numpy(img_norm.transpose((2, 0, 1)))

        return {
            'images': img_tensor,
            'labels_row': torch.from_numpy(labels_row),
            'labels_col': torch.from_numpy(labels_col),
            'labels_row_float': torch.from_numpy(labels_row_float.astype(np.float32)),
            'labels_col_float': torch.from_numpy(labels_col_float.astype(np.float32)),
        }


def ajustar_lr(optimizer, base_lrs, step, total_steps, warmup_iters, min_lr_factor=0.01):
    if step < warmup_iters:
        factor = float(step + 1) / float(max(1, warmup_iters))
    else:
        progress = float(step - warmup_iters) / float(max(1, total_steps - warmup_iters))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        factor = min_lr_factor + (1.0 - min_lr_factor) * cosine

    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg['lr'] = base_lr * factor


def guardar_grafica_loss(epochs, train_losses, val_losses, best_epoch, ruta_pdf):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_losses, label='Train Loss', color='#24305e', linewidth=1.8)
    ax.plot(epochs, val_losses, label='Val Loss', color='#2a9d8f', linewidth=1.8)

    if best_epoch is not None:
        best_val = val_losses[best_epoch - 1]
        ax.axvline(best_epoch, color='#e76f51', linestyle='--', linewidth=1.2, alpha=0.8)
        ax.scatter([best_epoch], [best_val], color='#e76f51', zorder=5,
                   label=f'Mejor Val (ep. {best_epoch}: {best_val:.4f})')

    ax.set_title('Curva de pérdida — UFLD v2 (ResNet-18 ImageNet, cabecera aleatoria)', fontsize=11, pad=10)
    ax.set_xlabel('Época')
    ax.set_ylabel('Loss')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description='Entrenamiento UFLD v2 (ImageNet backbone + cabecera aleatoria)')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr-head', type=float, default=1e-4)
    p.add_argument('--lr-backbone', type=float, default=1e-5)
    p.add_argument('--warmup-iters', type=int, default=250)
    p.add_argument('--val-ratio', type=float, default=0.20)
    p.add_argument('--block-size', type=int, default=50)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fp16', action='store_true', help='Activa autocast FP16 en el forward para ahorrar VRAM')
    p.add_argument('--patience', type=int, default=0, help='Early stopping en épocas (0 = desactivado)')
    p.add_argument('--out', type=str,
                   default=os.path.join(DIR_RAIZ, 'saved_models', 'ufld_v2_carla_roi30_imagenet.pth'))
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        print("[!] No se detectó GPU CUDA.")
        return

    fijar_semilla(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')

    cfg = Config.fromfile(os.path.join(DIR_UFLD2, 'configs', 'tusimple_res18.py'))
    cfg.data_root = os.path.join(DIR_RAIZ, 'tusimple_carla')
    cfg.batch_size = args.batch_size
    cfg.epoch = args.epochs
    cfg.use_aux = False
    cfg.crop_ratio = 1.0
    cfg.row_anchor = np.linspace(20, 680, cfg.num_row) / 720.0
    cfg.col_anchor = np.linspace(0, 1, cfg.num_col)

    train_samples, val_samples, cache = cargar_y_dividir_muestras(
        cfg.data_root, val_ratio=args.val_ratio, block_size=args.block_size
    )

    train_ds = CarlaUFLDv2Dataset(cfg.data_root, train_samples, cache, cfg, augment=True)
    val_ds = CarlaUFLDv2Dataset(cfg.data_root, val_samples, cache, cfg, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )

    print(f"GPU: {torch.cuda.get_device_name(0)} | FP16: {args.fp16}")
    print(f"Split por bloques ({args.block_size} frames): Train={len(train_ds)} ({len(train_loader)} batches) | Val={len(val_ds)} ({len(val_loader)} batches)")

    # get_model(cfg) devuelve ResNet-18 con pesos de ImageNet y cabecera aleatoria (sin checkpoint TuSimple)
    net = get_model(cfg)
    for param in net.parameters():
        param.requires_grad = True

    backbone_params = [p for n, p in net.named_parameters() if n.startswith('model.')]
    head_params = [p for n, p in net.named_parameters() if not n.startswith('model.')]
    if not backbone_params or not head_params:
        raise RuntimeError("No se pudieron separar los parámetros de backbone ('model.*') y cabecera.")

    n_bb = sum(p.numel() for p in backbone_params)
    n_hd = sum(p.numel() for p in head_params)
    print(f"Parámetros entrenables (100%): backbone={n_bb:,} (lr={args.lr_backbone:.1e}) | cabecera={n_hd:,} (lr={args.lr_head:.1e})")

    wd = cfg.weight_decay if getattr(cfg, 'weight_decay', None) is not None else 1e-4
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr_backbone, 'weight_decay': wd},
        {'params': head_params, 'lr': args.lr_head, 'weight_decay': wd},
    ])
    base_lrs = [args.lr_backbone, args.lr_head]
    total_steps = args.epochs * len(train_loader)
    scaler = torch.amp.GradScaler('cuda', enabled=args.fp16)

    loss_dict = get_loss_dict(cfg)
    train_metric_dict = get_metric_dict(cfg)
    val_metric_dict = get_metric_dict(cfg)
    logger = DummyLogger()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dir_plots = os.path.join(DIR_RAIZ, 'plots')
    os.makedirs(dir_plots, exist_ok=True)
    ruta_csv = os.path.join(dir_plots, 'ufld_v2_training_log.csv')
    ruta_pdf = os.path.join(dir_plots, 'ufld_v2_loss_curve.pdf')

    with open(ruta_csv, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss', 'lr_backbone', 'lr_head', 'seconds'])

    hist_epochs, hist_train_loss, hist_val_loss = [], [], []
    mejor_val_loss = float('inf')
    mejor_epoch = None
    epocas_sin_mejora = 0

    for epoch in range(args.epochs):
        t0 = time.time()
        if epoch == 0:
            torch.cuda.reset_peak_memory_stats()

        # ---------------- TRAIN ----------------
        net.train()
        reset_metrics(train_metric_dict)
        train_loss_acum = 0.0

        for b_idx, batch in enumerate(train_loader):
            global_step = epoch * len(train_loader) + b_idx
            ajustar_lr(optimizer, base_lrs, global_step, total_steps, args.warmup_iters)

            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast('cuda', enabled=args.fp16):
                results = inference_culane_tusimple(net, batch_gpu)
            results_fp32 = {
                k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in results.items()
            }
            loss = calc_loss(loss_dict, results_fp32, logger, global_step, epoch)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            update_metrics(train_metric_dict, results_fp32)
            train_loss_acum += loss.item()

        train_loss = train_loss_acum / len(train_loader)

        # ---------------- VAL ----------------
        net.eval()
        reset_metrics(val_metric_dict)
        val_loss_acum = 0.0

        with torch.no_grad():
            for b_idx, batch in enumerate(val_loader):
                batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast('cuda', enabled=args.fp16):
                    results = inference_culane_tusimple(net, batch_gpu)
                results_fp32 = {
                    k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                    for k, v in results.items()
                }
                loss = calc_loss(loss_dict, results_fp32, logger, 0, epoch)

                update_metrics(val_metric_dict, results_fp32)
                val_loss_acum += loss.item()

        val_loss = val_loss_acum / len(val_loader)
        dt = time.time() - t0
        lr_bb, lr_hd = optimizer.param_groups[0]['lr'], optimizer.param_groups[1]['lr']

        hist_epochs.append(epoch + 1)
        hist_train_loss.append(train_loss)
        hist_val_loss.append(val_loss)

        with open(ruta_csv, 'a', newline='') as f:
            csv.writer(f).writerow([epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{lr_bb:.2e}", f"{lr_hd:.2e}", f"{dt:.1f}"])

        marca = ""
        if val_loss < mejor_val_loss:
            mejor_val_loss = val_loss
            mejor_epoch = epoch + 1
            epocas_sin_mejora = 0
            torch.save({'model': net.state_dict(), 'epoch': mejor_epoch, 'val_loss': mejor_val_loss}, args.out)
            marca = " [Mejor Val]"
        else:
            epocas_sin_mejora += 1

        guardar_grafica_loss(hist_epochs, hist_train_loss, hist_val_loss, mejor_epoch, ruta_pdf)

        m_val = " | ".join(f"{n}: {op.get():.3f}" for n, op in zip(val_metric_dict['name'][:5], val_metric_dict['op'][:5]))
        vram_info = f" | VRAM pico: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB" if epoch == 0 else ""
        print(
            f"Época [{epoch+1:03d}/{args.epochs:03d}] ({dt:.1f}s) | "
            f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {lr_bb:.1e}/{lr_hd:.1e} | "
            f"{m_val}{vram_info}{marca}",
            flush=True
        )

        if args.patience > 0 and epocas_sin_mejora >= args.patience:
            print(f"Early stopping activado tras {args.patience} épocas sin mejora en validación.")
            break

    print(f"\nFinalizado. Mejor modelo (época {mejor_epoch}, Val Loss={mejor_val_loss:.4f}): {args.out}")
    print(f"Curva de loss: {ruta_pdf}")
    print(f"Log CSV: {ruta_csv}")


if __name__ == '__main__':
    main()
