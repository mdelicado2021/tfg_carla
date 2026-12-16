import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import csv
import time
import types
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_DEEPL = os.path.join(DIR_RAIZ, 'src', 'deepL')
DIR_UFLD2 = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection-v2')
DIR_PLOTS = os.path.join(DIR_RAIZ, 'plots')

sys.path.append(DIR_DEEPL)
sys.path.insert(0, DIR_UFLD2)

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

from unet_model import UNet
from model.model_culane import parsingNet

ROI_TOP_RATIO = 0.30
ROW_ANCHOR = np.linspace(20, 680, 56) / 720.0
COL_ANCHOR = np.linspace(0, 1, 41)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def cargar_modelos(device):
    unet_casera = UNet(n_channels=3, n_classes=1).to(device)
    unet_casera.load_state_dict(
        torch.load(os.path.join(DIR_RAIZ, 'saved_models', 'unet_casera_roi30.pth'),
                   map_location=device, weights_only=True)
    )
    unet_casera.eval()

    unet_smp = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1).to(device)
    unet_smp.load_state_dict(
        torch.load(os.path.join(DIR_RAIZ, 'saved_models', 'unet_smp_resnet18_roi30.pth'),
                   map_location=device, weights_only=True)
    )
    unet_smp.eval()

    ufld_v2 = parsingNet(
        pretrained=False,
        backbone='18',
        num_grid_row=100,
        num_cls_row=56,
        num_grid_col=100,
        num_cls_col=41,
        num_lane_on_row=4,
        num_lane_on_col=4,
        use_aux=False,
        input_height=320,
        input_width=800,
        fc_norm=False
    ).to(device)
    ckpt = torch.load(os.path.join(DIR_RAIZ, 'saved_models', 'ufld_v2_carla_roi30.pth'),
                      map_location='cpu', weights_only=True)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}
    ufld_v2.load_state_dict(state_dict, strict=True)
    ufld_v2.eval()

    return {
        'U-Net (Casera)': ('unet', unet_casera),
        'U-Net SMP (ResNet-18)': ('unet', unet_smp),
        'UFLD v2': ('ufld2', ufld_v2)
    }


def step_e2e_unet(modelo, img_rgb, device):
    h_orig, w_orig = img_rgb.shape[:2]
    y_start = int(h_orig * ROI_TOP_RATIO)
    img_roi = img_rgb[y_start:, :, :]
    img_small = cv2.resize(img_roi, (512, 256))
    tensor = torch.from_numpy(img_small.transpose((2, 0, 1))).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        salida = modelo(tensor)
        mask_small = (torch.sigmoid(salida) > 0.5).squeeze().cpu().numpy().astype(np.uint8)

    mask_roi = cv2.resize(mask_small, (w_orig, h_orig - y_start), interpolation=cv2.INTER_NEAREST)
    mascara = np.zeros((h_orig, w_orig), dtype=np.uint8)
    mascara[y_start:, :] = mask_roi
    return mascara


def step_e2e_ufld2(modelo, img_rgb, device):
    h_orig, w_orig = img_rgb.shape[:2]
    y_start = int(h_orig * ROI_TOP_RATIO)
    img_in = img_rgb[y_start:, :, :]
    h, w = img_in.shape[:2]

    img_res = cv2.resize(img_in, (800, 320)).astype(np.float32) / 255.0
    img_norm = (img_res - MEAN) / STD
    tensor = torch.from_numpy(img_norm.transpose((2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        pred = modelo(tensor)

    _, num_grid_row, num_cls_row, _ = pred['loc_row'].shape
    _, num_grid_col, num_cls_col, _ = pred['loc_col'].shape

    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()
    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()
    loc_row = pred['loc_row'].float().cpu()
    loc_col = pred['loc_col'].float().cpu()

    mask_roi = np.zeros((h, w), dtype=np.uint8)
    local_width = 1

    for i in [1, 2]:
        pts = []
        if valid_row[0, :, i].sum() > num_cls_row / 4:
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    lo = max(0, int(max_indices_row[0, k, i]) - local_width)
                    hi = min(num_grid_row - 1, int(max_indices_row[0, k, i]) + local_width)
                    all_ind = torch.arange(lo, hi + 1)
                    probs = torch.softmax(loc_row[0, all_ind, k, i], dim=0)
                    out_tmp = (probs * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * w
                    pts.append([int(round(float(out_tmp))), int(round(float(ROW_ANCHOR[k] * h)))])
        if len(pts) > 1:
            cv2.polylines(mask_roi, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], isClosed=False, color=1, thickness=6)

    for i in [0, 3]:
        pts = []
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    lo = max(0, int(max_indices_col[0, k, i]) - local_width)
                    hi = min(num_grid_col - 1, int(max_indices_col[0, k, i]) + local_width)
                    all_ind = torch.arange(lo, hi + 1)
                    probs = torch.softmax(loc_col[0, all_ind, k, i], dim=0)
                    out_tmp = (probs * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_col - 1) * h
                    pts.append([int(round(float(COL_ANCHOR[k] * w))), int(round(float(out_tmp)))])
        if len(pts) > 1:
            cv2.polylines(mask_roi, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], isClosed=False, color=1, thickness=6)

    mascara = np.zeros((h_orig, w_orig), dtype=np.uint8)
    mascara[y_start:, :] = mask_roi
    return mascara


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def medir_dispositivo(device, frames_rgb, n_warmup=25, n_iters=120):
    modelos = cargar_modelos(device)
    resultados = {}

    for nombre, (tipo, modelo) in modelos.items():
        # 1. Medición Forward puro (tensor ya en dispositivo)
        shape = (1, 3, 256, 512) if tipo == 'unet' else (1, 3, 320, 800)
        dummy = torch.randn(shape, device=device)

        with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            for _ in range(n_warmup):
                _ = modelo(dummy)
            sync(device)

            tiempos_fwd = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = modelo(dummy)
                sync(device)
                tiempos_fwd.append((time.perf_counter() - t0) * 1000.0)

        # 2. Medición End-to-End (ROI + resize + H2D + forward + postproceso)
        fn_e2e = step_e2e_unet if tipo == 'unet' else step_e2e_ufld2
        for i in range(n_warmup):
            _ = fn_e2e(modelo, frames_rgb[i % len(frames_rgb)], device)
        sync(device)

        tiempos_e2e = []
        for i in range(n_iters):
            img = frames_rgb[i % len(frames_rgb)]
            t0 = time.perf_counter()
            _ = fn_e2e(modelo, img, device)
            sync(device)
            tiempos_e2e.append((time.perf_counter() - t0) * 1000.0)

        fwd_ms = float(np.mean(tiempos_fwd))
        e2e_ms = float(np.mean(tiempos_e2e))
        e2e_std = float(np.std(tiempos_e2e))
        fps_e2e = 1000.0 / e2e_ms

        resultados[nombre] = {
            'fwd_ms': fwd_ms,
            'e2e_ms': e2e_ms,
            'e2e_std': e2e_std,
            'fps': fps_e2e
        }

    return resultados


def main():
    os.makedirs(DIR_PLOTS, exist_ok=True)
    dir_rgb = os.path.join(DIR_RAIZ, 'eval_dataset_town04_clear', 'rgb')

    if os.path.exists(dir_rgb):
        nombres_img = sorted(os.listdir(dir_rgb))[:60]
        frames_rgb = [cv2.cvtColor(cv2.imread(os.path.join(dir_rgb, n)), cv2.COLOR_BGR2RGB) for n in nombres_img]
    else:
        frames_rgb = [np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8) for _ in range(10)]

    res_total = {}
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Midiendo latencia en GPU ({gpu_name})...")
        res_total['GPU'] = medir_dispositivo(torch.device('cuda'), frames_rgb, n_warmup=30, n_iters=150)

    print("Midiendo latencia en CPU...")
    res_total['CPU'] = medir_dispositivo(torch.device('cpu'), frames_rgb, n_warmup=10, n_iters=40)

    ruta_csv = os.path.join(DIR_PLOTS, 'metricas_latencia.csv')
    with open(ruta_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Dispositivo', 'Modelo', 'Forward_ms', 'EndToEnd_ms', 'Std_ms', 'FPS_EndToEnd'])

        for disp, datos in res_total.items():
            print(f"\n================ LATENCIA DE INFERENCIA ({disp}) ================")
            print(f"{'Modelo':<25} | {'Forward (ms)':>12} | {'Pipeline E2E (ms)':>17} | {'FPS (E2E)':>10}")
            print("-" * 73)
            for modelo, m in datos.items():
                print(f"{modelo:<25} | {m['fwd_ms']:12.2f} | {m['e2e_ms']:10.2f} ± {m['e2e_std']:4.2f} | {m['fps']:10.1f}")
                writer.writerow([disp, modelo, f"{m['fwd_ms']:.2f}", f"{m['e2e_ms']:.2f}", f"{m['e2e_std']:.2f}", f"{m['fps']:.1f}"])

    # Gráfica comparativa GPU vs CPU (Latencia E2E y FPS)
    modelos_orden = ['U-Net (Casera)', 'U-Net SMP (ResNet-18)', 'UFLD v2']
    etiquetas_x = ['U-Net\n(Casera)', 'U-Net SMP\n(ResNet-18)', 'UFLD v2']
    x = np.arange(len(modelos_orden))
    ancho = 0.32

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    if 'GPU' in res_total:
        gpu_ms = [res_total['GPU'][m]['e2e_ms'] for m in modelos_orden]
        cpu_ms = [res_total['CPU'][m]['e2e_ms'] for m in modelos_orden]
        b1 = ax1.bar(x - ancho/2, gpu_ms, ancho, label='GPU (CUDA)', color='#2a9d8f')
        b2 = ax1.bar(x + ancho/2, cpu_ms, ancho, label='CPU', color='#24305e')
        for bars in (b1, b2):
            for bar in bars:
                yval = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.8, f'{yval:.1f}',
                         ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.set_ylim(0, max(cpu_ms) * 1.18)
        ax1.legend()

        gpu_fps = [res_total['GPU'][m]['fps'] for m in modelos_orden]
        cpu_fps = [res_total['CPU'][m]['fps'] for m in modelos_orden]
        b3 = ax2.bar(x - ancho/2, gpu_fps, ancho, label='GPU (CUDA)', color='#2a9d8f')
        b4 = ax2.bar(x + ancho/2, cpu_fps, ancho, label='CPU', color='#24305e')
        for bars in (b3, b4):
            for bar in bars:
                yval = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f'{yval:.1f}',
                         ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax2.set_ylim(0, max(gpu_fps) * 1.18)
        ax2.legend()

    ax1.set_title('Latencia Pipeline Completo (ms) — Menor es mejor', fontsize=11, pad=12)
    ax1.set_ylabel('Milisegundos (ms)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas_x)
    ax1.grid(axis='y', linestyle='--', alpha=0.6)

    ax2.set_title('Rendimiento en Tiempo Real (FPS) — Mayor es mejor', fontsize=11, pad=12)
    ax2.set_ylabel('Fotogramas por segundo (FPS)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(etiquetas_x)
    ax2.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout()
    ruta_pdf = os.path.join(DIR_PLOTS, 'comparativa_latencia.pdf')
    plt.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"\nGráfica guardada en: {ruta_pdf}")
    print(f"Tabla CSV guardada en: {ruta_csv}")


if __name__ == '__main__':
    main()
