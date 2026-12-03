import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import csv
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_DEEPL = os.path.join(DIR_RAIZ, 'src', 'deepL')
import types

DIR_UFLD_SRC = os.path.join(DIR_RAIZ, 'src', 'external', 'autonomous-driving-carla', 'src')
DIR_UFLD2 = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection-v2')
DIR_PLOTS = os.path.join(DIR_RAIZ, 'plots')

sys.path.append(DIR_DEEPL)
sys.path.append(DIR_UFLD_SRC)
sys.path.insert(0, DIR_UFLD2)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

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
from ultrafastLaneDetector import UltrafastLaneDetector, ModelType
from model.model_culane import parsingNet
from metrics import extraer_mascara_gt, calcular_metricas


def inicializar_ufld(use_gpu, nombre_archivo):
    archivo_pesos = os.path.join(DIR_RAIZ, 'saved_models', nombre_archivo)
    _torch_load_original = torch.load

    def _torch_load_cpu(*args, **kwargs):
        kwargs['map_location'] = 'cpu'
        ckpt = _torch_load_original(*args, **kwargs)
        # Eliminar ramas auxiliares de entrenamiento (aux_header) no usadas en inferencia
        if isinstance(ckpt, dict):
            if 'model' in ckpt and isinstance(ckpt['model'], dict):
                ckpt['model'] = {k: v for k, v in ckpt['model'].items() if not k.startswith('aux_header')}
            else:
                ckpt = {k: v for k, v in ckpt.items() if not k.startswith('aux_header')}
        return ckpt

    torch.load = _torch_load_cpu
    try:
        modelo = UltrafastLaneDetector(
            archivo_pesos,
            ModelType.TUSIMPLE,
            use_gpu=use_gpu
        )
    finally:
        torch.load = _torch_load_original

    return modelo


def predecir_thresholding(img_rgb):
    gris = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, mascara = cv2.threshold(gris, 200, 1, cv2.THRESH_BINARY)
    mascara[:int(mascara.shape[0] * 0.5), :] = 0
    return mascara


def predecir_unet(modelo, img_rgb, size_wh, device):
    h_orig, w_orig = img_rgb.shape[:2]
    img_small = cv2.resize(img_rgb, size_wh)
    tensor = torch.from_numpy(img_small.transpose((2, 0, 1))).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        salida = modelo(tensor)
        mask_small = (torch.sigmoid(salida) > 0.5).squeeze().cpu().numpy().astype(np.uint8)

    return cv2.resize(mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)


def predecir_unet_smp(modelo, img_rgb, device):
    h_orig, w_orig = img_rgb.shape[:2]
    y_start = int(h_orig * 0.40)
    img_roi = img_rgb[y_start:, :, :]

    img_small = cv2.resize(img_roi, (512, 256))
    tensor = torch.from_numpy(img_small.transpose((2, 0, 1))).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        salida = modelo(tensor)
        mask_small = (torch.sigmoid(salida) > 0.5).squeeze().cpu().numpy().astype(np.uint8)

    mask_roi = cv2.resize(mask_small, (w_orig, h_orig - y_start), interpolation=cv2.INTER_NEAREST)
    mascara_completa = np.zeros((h_orig, w_orig), dtype=np.uint8)
    mascara_completa[y_start:, :] = mask_roi
    return mascara_completa


def predecir_ufld(modelo_ufld, img_bgr):
    h, w = img_bgr.shape[:2]
    grosor = 8 if w >= 1280 else 4

    modelo_ufld.detect_lanes(img_bgr)
    mascara = np.zeros((h, w), dtype=np.uint8)

    escala_x = w / float(modelo_ufld.cfg.img_w)
    escala_y = h / float(modelo_ufld.cfg.img_h)

    for lane in modelo_ufld.lanes_points:
        if len(lane) > 1:
            pts = np.array(
                [[int(round(x * escala_x)), int(round(y * escala_y))] for x, y in lane],
                dtype=np.int32
            ).reshape((-1, 1, 2))
            cv2.polylines(mascara, [pts], isClosed=False, color=1, thickness=grosor)

    return mascara


def inicializar_ufld_v2(device, nombre_archivo='ufld_v2_carla.pth'):
    archivo_pesos = os.path.join(DIR_RAIZ, 'saved_models', nombre_archivo)
    modelo = parsingNet(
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

    ckpt = torch.load(archivo_pesos, map_location='cpu', weights_only=True)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}
    modelo.load_state_dict(state_dict, strict=True)
    modelo.eval()
    return modelo


def predecir_ufld_v2(modelo, img_rgb, device):
    h, w = img_rgb.shape[:2]
    grosor = 8 if w >= 1280 else 4

    row_anchor = np.linspace(160, 710, 56) / 720.0
    col_anchor = np.linspace(0, 1, 41)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    resize_h = int(320 / 0.8)
    img_res = cv2.resize(img_rgb, (800, resize_h))
    img_crop = img_res[resize_h - 320:, :, :].astype(np.float32) / 255.0
    img_norm = (img_crop - mean) / std
    tensor = torch.from_numpy(img_norm.transpose((2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = modelo(tensor)

    _, num_grid_row, num_cls_row, _ = pred['loc_row'].shape
    _, num_grid_col, num_cls_col, _ = pred['loc_col'].shape

    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()
    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()
    loc_row = pred['loc_row'].cpu()
    loc_col = pred['loc_col'].cpu()

    mascara = np.zeros((h, w), dtype=np.uint8)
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
                    pts.append([int(round(float(out_tmp))), int(round(float(row_anchor[k] * h)))])
        if len(pts) > 1:
            cv2.polylines(mascara, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], isClosed=False, color=1, thickness=grosor)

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
                    pts.append([int(round(float(col_anchor[k] * w))), int(round(float(out_tmp)))])
        if len(pts) > 1:
            cv2.polylines(mascara, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], isClosed=False, color=1, thickness=grosor)

    return mascara


def crear_overlay_error(img_bgr, pred_mask, gt_mask, titulo):
    pred = (pred_mask > 0)
    gt = (gt_mask > 0)

    tp = np.logical_and(pred, gt)
    fp = np.logical_and(pred, np.logical_not(gt))
    fn = np.logical_and(np.logical_not(pred), gt)

    capa = np.zeros_like(img_bgr)
    capa[tp] = [0, 255, 0]     # Verde: Acierto
    capa[fp] = [0, 0, 255]     # Rojo: Falso positivo
    capa[fn] = [255, 140, 0]   # Azul: Carril perdido

    mezcla = cv2.addWeighted(img_bgr, 0.75, capa, 0.65, 0)
    cv2.rectangle(mezcla, (0, 0), (440, 38), (20, 20, 20), -1)
    cv2.putText(mezcla, titulo, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return mezcla


def guardar_mosaico_visual(nombre_img, img_bgr, gt_mask, preds_dict, dir_visual):
    panel_gt = img_bgr.copy()
    capa_gt = np.zeros_like(img_bgr)
    capa_gt[gt_mask > 0] = [0, 255, 0]
    panel_gt = cv2.addWeighted(panel_gt, 0.75, capa_gt, 0.65, 0)
    cv2.rectangle(panel_gt, (0, 0), (580, 38), (20, 20, 20), -1)
    cv2.putText(panel_gt, "Ground Truth (CARLA) | Verde=TP Rojo=FP Azul=FN",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    paneles = [panel_gt]
    for nombre_modelo, pred_mask in preds_dict.items():
        titulo = nombre_modelo.replace('\n', ' ')
        paneles.append(crear_overlay_error(img_bgr, pred_mask, gt_mask, titulo))

    mosaico = np.vstack(paneles)
    escala = 900.0 / mosaico.shape[1]
    mosaico_small = cv2.resize(mosaico, (900, int(mosaico.shape[0] * escala)))
    cv2.imwrite(os.path.join(dir_visual, f"debug_{nombre_img}"), mosaico_small)


def main():
    carpeta_dataset = sys.argv[1] if len(sys.argv) > 1 else 'eval_dataset_town04_clear'
    ruta_dataset = os.path.join(DIR_RAIZ, carpeta_dataset)
    dir_rgb = os.path.join(ruta_dataset, 'rgb')
    dir_sem = os.path.join(ruta_dataset, 'semantic')

    if not os.path.exists(dir_rgb):
        print(f"[!] No existe la carpeta: {dir_rgb}")
        return

    etiqueta_escenario = carpeta_dataset.replace('eval_dataset_', '').replace('eval_dataset', 'default')
    dir_visual = os.path.join(DIR_PLOTS, f'visual_{etiqueta_escenario}')
    os.makedirs(DIR_PLOTS, exist_ok=True)
    os.makedirs(dir_visual, exist_ok=True)

    use_gpu = torch.cuda.is_available()
    device = torch.device('cuda' if use_gpu else 'cpu')
    print(f"Evaluando escenario '{etiqueta_escenario}' en: {device}")

    imagenes = sorted(os.listdir(dir_rgb))

    unet_casera = UNet(n_channels=3, n_classes=1).to(device)
    unet_casera.load_state_dict(
        torch.load(os.path.join(DIR_RAIZ, 'saved_models', 'unet_carla_carriles.pth'),
                   map_location=device, weights_only=True)
    )
    unet_casera.eval()

    unet_smp = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1).to(device)
    unet_smp.load_state_dict(
        torch.load(os.path.join(DIR_RAIZ, 'saved_models', 'unet_smp_resnet18.pth'),
                   map_location=device, weights_only=True)
    )
    unet_smp.eval()

    ufld_base = inicializar_ufld(use_gpu, 'ufld_carla_best.pth')
    ufld_ft = inicializar_ufld(use_gpu, 'ufld_carla_finetuned.pth')
    ufld_v2_base = inicializar_ufld_v2(device, 'ufld_v2_tusimple_pretrained.pth')
    ufld_v2 = inicializar_ufld_v2(device, 'ufld_v2_carla.pth')

    acumulado = {
        'Thresholding': [],
        'U-Net (Casera)': [],
        'U-Net SMP\n(ResNet-18)': [],
        'UFLD\n(Sin Fine-Tuning)': [],
        'UFLD\n(Fine-Tuned)': [],
        'UFLD v2\n(Sin Fine-Tuning)': [],
        'UFLD v2\n(Fine-Tuned)': []
    }

    print(f"Procesando {len(imagenes)} fotogramas...")
    for idx, nombre in enumerate(imagenes, 1):
        img_bgr = cv2.imread(os.path.join(dir_rgb, nombre))
        img_sem_bgr = cv2.imread(os.path.join(dir_sem, nombre))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gt = extraer_mascara_gt(img_sem_bgr)

        preds = {
            'Thresholding': predecir_thresholding(img_rgb),
            'U-Net (Casera)': predecir_unet(unet_casera, img_rgb, (400, 300), device),
            'U-Net SMP\n(ResNet-18)': predecir_unet_smp(unet_smp, img_rgb, device),
            'UFLD\n(Sin Fine-Tuning)': predecir_ufld(ufld_base, img_bgr),
            'UFLD\n(Fine-Tuned)': predecir_ufld(ufld_ft, img_bgr),
            'UFLD v2\n(Sin Fine-Tuning)': predecir_ufld_v2(ufld_v2_base, img_rgb, device),
            'UFLD v2\n(Fine-Tuned)': predecir_ufld_v2(ufld_v2, img_rgb, device)
        }

        for nombre_modelo, mask_pred in preds.items():
            acumulado[nombre_modelo].append(calcular_metricas(mask_pred, gt))

        if idx == 1 or idx % 30 == 0:
            guardar_mosaico_visual(nombre, img_bgr, gt, preds, dir_visual)

        if idx % 30 == 0 or idx == len(imagenes):
            print(f"  Evaluadas {idx}/{len(imagenes)} imágenes")

    resumen = {}
    print(f"\n================ RESULTADOS DE CALIDAD ({etiqueta_escenario.upper()}) ================")
    print(f"{'Modelo':<25} | {'IoU':>7} | {'F1-Score':>8} | {'Precision':>9} | {'Recall':>7}")
    print("-" * 68)

    ruta_csv = os.path.join(DIR_PLOTS, f'metricas_calidad_{etiqueta_escenario}.csv')
    with open(ruta_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Modelo', 'IoU', 'F1-Score', 'Precision', 'Recall'])

        for nombre_modelo, lista_m in acumulado.items():
            nombre_limpio = nombre_modelo.replace('\n', ' ')
            m_iou = np.mean([x['iou'] for x in lista_m])
            m_f1 = np.mean([x['f1'] for x in lista_m])
            m_prec = np.mean([x['precision'] for x in lista_m])
            m_rec = np.mean([x['recall'] for x in lista_m])

            resumen[nombre_modelo] = (m_iou, m_f1, m_prec, m_rec)
            print(f"{nombre_limpio:<25} | {m_iou:7.4f} | {m_f1:8.4f} | {m_prec:9.4f} | {m_rec:7.4f}")
            writer.writerow([nombre_limpio, f"{m_iou:.4f}", f"{m_f1:.4f}", f"{m_prec:.4f}", f"{m_rec:.4f}"])

    nombres = list(resumen.keys())
    ious = [resumen[n][0] for n in nombres]
    f1s = [resumen[n][1] for n in nombres]

    x = np.arange(len(nombres))
    ancho = 0.35

    plt.figure(figsize=(14.5, 6))
    b1 = plt.bar(x - ancho/2, ious, ancho, label='IoU', color='#24305e')
    b2 = plt.bar(x + ancho/2, f1s, ancho, label='F1-Score (Dice)', color='#2a9d8f')

    for bars in (b1, b2):
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.015,
                     f'{yval:.3f}', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    plt.ylim(0, 1.12)
    plt.xticks(x, nombres, fontsize=10.5)
    plt.title(f'Calidad de Segmentación de Carriles ({etiqueta_escenario})', fontsize=13, pad=15)
    plt.ylabel('Puntuación (0.0 - 1.0)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    ruta_pdf = os.path.join(DIR_PLOTS, f'comparativa_calidad_{etiqueta_escenario}.pdf')
    plt.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"\nGráfica guardada en: {ruta_pdf}")
    print(f"Tabla CSV guardada en: {ruta_csv}")
    print(f"Mosaicos visuales guardados en: {dir_visual}/")


if __name__ == '__main__':
    main()