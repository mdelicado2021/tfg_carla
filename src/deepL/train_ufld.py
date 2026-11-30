import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import time
import torch
import numpy as np
from addict import Dict

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_UFLD_TRAIN = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection')
sys.path.insert(0, DIR_UFLD_TRAIN)

# Alinear las 56 anclas verticales con ultrafastLaneDetector.py antes de importar dataloader
import data.constant as ufld_const
ufld_const.tusimple_row_anchor = [int(x) for x in np.linspace(115, 287, 56)]

from model.model import parsingNet
from data.dataloader import get_train_loader
from utils.factory import get_metric_dict, get_loss_dict, get_optimizer, get_scheduler
from utils.metrics import update_metrics, reset_metrics


def construir_config():
    return Dict({
        'dataset': 'Tusimple',
        'data_root': os.path.join(DIR_RAIZ, 'tusimple_carla'),
        'epoch': 50,
        'batch_size': 8,
        'optimizer': 'Adam',
        'learning_rate': 3e-4,
        'weight_decay': 1e-4,
        'momentum': 0.9,
        'scheduler': 'cos',
        'gamma': 0.1,
        'warmup': 'linear',
        'warmup_iters': 50,
        'backbone': '18',
        'griding_num': 100,
        'use_aux': True,
        'sim_loss_w': 1.0,
        'shp_loss_w': 0.0,
        'num_lanes': 4
    })


def main():
    if not torch.cuda.is_available():
        print("[!] No se detectó GPU CUDA. El entrenamiento requiere GPU.")
        return

    torch.backends.cudnn.benchmark = True
    cfg = construir_config()

    ruta_pesos_base = os.path.join(DIR_RAIZ, 'saved_models', 'ufld_carla_best.pth')
    ruta_pesos_out = os.path.join(DIR_RAIZ, 'saved_models', 'ufld_carla_finetuned.pth')

    print("Cargando dataset TuSimple-CARLA...")
    train_loader, cls_num_per_lane = get_train_loader(
        cfg.batch_size, cfg.data_root, cfg.griding_num,
        cfg.dataset, cfg.use_aux, distributed=False, num_lanes=cfg.num_lanes
    )

    net = parsingNet(
        pretrained=True,
        backbone=cfg.backbone,
        size=(288, 800),
        cls_dim=(cfg.griding_num + 1, cls_num_per_lane, cfg.num_lanes),
        use_aux=cfg.use_aux
    ).cuda()

    formato_clave = 'model_state_dict'
    if os.path.exists(ruta_pesos_base):
        print(f"Cargando pesos base desde: {ruta_pesos_base}")
        ckpt = torch.load(ruta_pesos_base, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            state_dict = ckpt['model_state_dict']
            formato_clave = 'model_state_dict'
        elif isinstance(ckpt, dict) and 'model' in ckpt:
            state_dict = ckpt['model']
            formato_clave = 'model'
        else:
            state_dict = ckpt
            formato_clave = None

        state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}
        incompatibles = net.load_state_dict(state_dict, strict=False)
        print(f"Pesos cargados correctamente (claves auxiliares omitidas: {len(incompatibles.missing_keys)})")

    optimizer = get_optimizer(net, cfg)
    scheduler = get_scheduler(optimizer, cfg, len(train_loader))
    metric_dict = get_metric_dict(cfg)
    loss_dict = get_loss_dict(cfg)

    mejor_loss = float('inf')
    print(f"Iniciando fine-tuning durante {cfg.epoch} épocas ({len(train_loader)} batches/época)...")

    for epoch in range(cfg.epoch):
        net.train()
        t0 = time.time()
        loss_acumulada = 0.0

        for b_idx, data_label in enumerate(train_loader):
            reset_metrics(metric_dict)
            global_step = epoch * len(train_loader) + b_idx

            img, cls_label, seg_label = data_label
            img = img.cuda()
            cls_label = cls_label.long().cuda()
            seg_label = seg_label.long().cuda()

            cls_out, seg_out = net(img)
            results = {
                'cls_out': cls_out,
                'cls_label': cls_label,
                'seg_out': seg_out,
                'seg_label': seg_label
            }

            loss = 0.0
            for i in range(len(loss_dict['name'])):
                datas = [results[src] for src in loss_dict['data_src'][i]]
                loss += loss_dict['op'][i](*datas) * loss_dict['weight'][i]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step(global_step)

            results['cls_out'] = torch.argmax(results['cls_out'], dim=1)
            results['seg_out'] = torch.argmax(results['seg_out'], dim=1)
            update_metrics(metric_dict, results)

            loss_acumulada += float(loss)

        loss_media = loss_acumulada / len(train_loader)
        dt = time.time() - t0
        metricas_str = " | ".join(
            f"{name}: {op.get():.3f}" for name, op in zip(metric_dict['name'], metric_dict['op'])
        )

        marca = ""
        if loss_media < mejor_loss:
            mejor_loss = loss_media
            salida_ckpt = {formato_clave: net.state_dict()} if formato_clave else net.state_dict()
            torch.save(salida_ckpt, ruta_pesos_out)
            marca = " [Guardado mejor modelo]"

        print(f"Época [{epoch + 1:02d}/{cfg.epoch:02d}] ({dt:.1f}s) - Loss: {loss_media:.4f} | {metricas_str}{marca}")

    print(f"\nEntrenamiento finalizado. Mejor modelo guardado en: {ruta_pesos_out}")


if __name__ == '__main__':
    main()