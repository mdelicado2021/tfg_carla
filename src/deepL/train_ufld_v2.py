import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import json
import time
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_UFLD2 = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection-v2')
sys.path.insert(0, DIR_UFLD2)

import types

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
from utils.factory import get_loss_dict, get_metric_dict, get_optimizer, get_scheduler
from utils.metrics import update_metrics, reset_metrics


class DummyLogger:
    def add_scalar(self, *args, **kwargs):
        pass


class CarlaUFLDv2Dataset(Dataset):
    def __init__(self, data_root, cfg, augment=True):
        self.data_root = data_root
        self.cfg = cfg
        self.augment = augment
        self.orig_w = 1280.0
        self.orig_h = 720.0

        with open(os.path.join(data_root, 'train_gt.txt'), 'r', encoding='utf-8') as f:
            self.samples = [line.strip().split()[0].lstrip('/') for line in f if line.strip()]

        with open(os.path.join(data_root, 'tusimple_anno_cache.json'), 'r', encoding='utf-8') as f:
            self.cache = json.load(f)

        self.interp_loc_row = cfg.row_anchor * self.orig_h
        self.interp_loc_col = cfg.col_anchor * self.orig_w

        for _attr, _val in list(self.__dict__.items()):
            if isinstance(_val, list) and len(_val) > 0:
                if isinstance(_val[0], str):
                    setattr(self, _attr, [x for x in _val if x.split()[0].lstrip('/') in self.cache])
                elif isinstance(_val[0], (tuple, list)) and isinstance(_val[0][0], str):
                    setattr(self, _attr, [x for x in _val if x[0].lstrip('/') in self.cache])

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


def main():
    if not torch.cuda.is_available():
        print("[!] No se detectó GPU CUDA.")
        return

    torch.backends.cudnn.benchmark = True
    cfg = Config.fromfile(os.path.join(DIR_UFLD2, 'configs', 'tusimple_res18.py'))
    cfg.data_root = os.path.join(DIR_RAIZ, 'tusimple_carla')
    cfg.batch_size = 8
    cfg.epoch = 15
    cfg.optimizer = 'Adam'
    cfg.learning_rate = 5e-5
    cfg.scheduler = 'cos'
    cfg.warmup = 'linear'
    cfg.warmup_iters = 50
    cfg.use_aux = False
    cfg.crop_ratio = 1.0
    cfg.row_anchor = np.linspace(20, 680, cfg.num_row) / 720.0
    cfg.col_anchor = np.linspace(0, 1, cfg.num_col)

    dataset = CarlaUFLDv2Dataset(cfg.data_root, cfg, augment=True)
    train_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=2, drop_last=False)
    print(f"Dataset UFLD v2 cargado: {len(dataset)} imágenes ({len(train_loader)} batches/época)")

    net = get_model(cfg)
    ruta_pre = os.path.join(DIR_RAIZ, 'saved_models', 'ufld_v2_tusimple_pretrained.pth')
    if os.path.exists(ruta_pre):
        ckpt_pre = torch.load(ruta_pre, map_location='cpu', weights_only=False)
        sd = ckpt_pre['model'] if isinstance(ckpt_pre, dict) and 'model' in ckpt_pre else ckpt_pre
        sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True)
        print(f"Pesos preentrenados TuSimple cargados para fine-tuning: {ruta_pre}")
    # Congelar backbone ResNet-18 para preservar invariancia frente a reflejos y lluvia
    for name, param in net.model.named_parameters():
        param.requires_grad = ('layer3' in name or 'layer4' in name)
    optimizer = get_optimizer(net, cfg)
    scheduler = get_scheduler(optimizer, cfg, len(train_loader))
    loss_dict = get_loss_dict(cfg)
    metric_dict = get_metric_dict(cfg)
    logger = DummyLogger()

    os.makedirs(os.path.join(DIR_RAIZ, 'saved_models'), exist_ok=True)
    ruta_salida = os.path.join(DIR_RAIZ, 'saved_models', 'ufld_v2_carla_roi30.pth')
    mejor_loss = float('inf')

    for epoch in range(cfg.epoch):
        net.train()
        t0 = time.time()
        loss_acum = 0.0

        for b_idx, batch in enumerate(train_loader):
            reset_metrics(metric_dict)
            global_step = epoch * len(train_loader) + b_idx

            batch_gpu = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            results = inference_culane_tusimple(net, batch_gpu)
            loss = calc_loss(loss_dict, results, logger, global_step, epoch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step(global_step)

            update_metrics(metric_dict, results)
            loss_acum += float(loss)

        loss_media = loss_acum / len(train_loader)
        dt = time.time() - t0
        m_str = " | ".join(f"{n}: {op.get():.3f}" for n, op in zip(metric_dict['name'][:5], metric_dict['op'][:5]))

        marca = ""
        if loss_media < mejor_loss:
            mejor_loss = loss_media
            torch.save({'model': net.state_dict()}, ruta_salida)
            marca = " [Guardado mejor modelo]"

        print(f"Época [{epoch+1:02d}/{cfg.epoch:02d}] ({dt:.1f}s) - Loss: {loss_media:.4f} | {m_str}{marca}")

    print(f"\nEntrenamiento UFLD v2 finalizado. Mejor modelo guardado en: {ruta_salida}")


if __name__ == '__main__':
    main()
