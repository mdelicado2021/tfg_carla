import os
import sys
import types
import cv2
import numpy as np
import torch

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_UFLD2 = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection-v2')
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

from model.model_culane import parsingNet

ROI_TOP_RATIO = 0.30
ROW_ANCHOR = np.linspace(20, 680, 56) / 720.0
COL_ANCHOR = np.linspace(0, 1, 41)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
KERNEL_GEOM = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def cargar_ufld2(ruta_pth, device):
    net = parsingNet(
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
    ckpt = torch.load(ruta_pth, map_location='cpu', weights_only=True)
    sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


def predecir_mascara(net, img_rgb, device):
    h_orig, w_orig = img_rgb.shape[:2]
    y_start = int(h_orig * ROI_TOP_RATIO)
    img_in = img_rgb[y_start:, :, :]
    h, w = img_in.shape[:2]

    img_res = cv2.resize(img_in, (800, 320)).astype(np.float32) / 255.0
    img_norm = (img_res - MEAN) / STD
    tensor = torch.from_numpy(img_norm.transpose((2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = net(tensor)

    _, num_grid_row, num_cls_row, _ = pred['loc_row'].shape
    _, num_grid_col, num_cls_col, _ = pred['loc_col'].shape

    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()
    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()
    loc_row = pred['loc_row'].float().cpu()
    loc_col = pred['loc_col'].float().cpu()

    mask_roi = np.zeros((h, w), dtype=np.uint8)
    thickness = 6 if w_orig <= 900 else 8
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
            cv2.polylines(mask_roi, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, 1, thickness)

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
            cv2.polylines(mask_roi, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, 1, thickness)

    mascara = np.zeros((h_orig, w_orig), dtype=np.uint8)
    mascara[y_start:, :] = mask_roi
    return mascara


def calcular_metricas(pred, gt):
    tp = float(np.logical_and(pred == 1, gt == 1).sum())
    fp = float(np.logical_and(pred == 1, gt == 0).sum())
    fn = float(np.logical_and(pred == 0, gt == 1).sum())

    eps = 1e-6
    iou = tp / (tp + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)

    gt_dil = cv2.dilate(gt, KERNEL_GEOM)
    pred_dil = cv2.dilate(pred, KERNEL_GEOM)
    prec_g = float(np.logical_and(pred == 1, gt_dil == 1).sum()) / (float(pred.sum()) + eps)
    rec_g = float(np.logical_and(gt == 1, pred_dil == 1).sum()) / (float(gt.sum()) + eps)
    f1_g = 2 * prec_g * rec_g / (prec_g + rec_g + eps)
    return iou, f1, f1_g, prec, rec


def overlay_error(img_bgr, pred, gt, titulo):
    out = img_bgr.copy()
    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)
    out[tp] = (0, 255, 0)
    out[fp] = (0, 0, 255)
    out[fn] = (255, 0, 0)
    cv2.putText(out, titulo, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def evaluar_escenario(escenario, modelos, device):
    dir_esc = os.path.join(DIR_RAIZ, escenario)
    dir_rgb = os.path.join(dir_esc, 'rgb')
    dir_sem = os.path.join(dir_esc, 'semantic')
    if not os.path.exists(dir_rgb) or not os.path.exists(dir_sem):
        print(f"[!] No existe {escenario}, saltando.")
        return

    nombres = sorted(os.listdir(dir_rgb))
    idxs_vis = {0, 29, 59, 89, 119, 149}
    dir_vis = os.path.join(DIR_RAIZ, 'plots', f'compare_ufld_v2_{escenario.replace("eval_dataset_", "")}')
    os.makedirs(dir_vis, exist_ok=True)

    acum = {k: [] for k in modelos}
    for i, nombre in enumerate(nombres):
        img_bgr = cv2.imread(os.path.join(dir_rgb, nombre))
        ruta_sem = os.path.join(dir_sem, nombre)
        if not os.path.exists(ruta_sem):
            ruta_sem = os.path.join(dir_sem, os.path.splitext(nombre)[0] + '.png')
        sem_bgr = cv2.imread(ruta_sem)
        if img_bgr is None or sem_bgr is None:
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gt = np.all(sem_bgr == [50, 234, 157], axis=-1).astype(np.uint8)

        paneles = []
        if i in idxs_vis:
            gt_vis = img_bgr.copy()
            gt_vis[gt == 1] = (0, 255, 255)
            cv2.putText(gt_vis, 'Ground Truth', (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            paneles.append(gt_vis)

        for k, net in modelos.items():
            pred = predecir_mascara(net, img_rgb, device)
            acum[k].append(calcular_metricas(pred, gt))
            if i in idxs_vis:
                paneles.append(overlay_error(img_bgr, pred, gt, k))

        if i in idxs_vis:
            cv2.imwrite(os.path.join(dir_vis, f'cmp_{i:04d}.png'), np.hstack(paneles))

    print(f"\n========== COMPARATIVA UFLD v2 ({escenario}) ==========")
    print(f"{'Modelo':<28} | {'IoU':>7} | {'F1':>7} | {'F1 Geom':>7} | {'Prec':>7} | {'Recall':>7}")
    print("-" * 78)
    for k, vals in acum.items():
        arr = np.mean(vals, axis=0)
        print(f"{k:<28} | {arr[0]:7.4f} | {arr[1]:7.4f} | {arr[2]:7.4f} | {arr[3]:7.4f} | {arr[4]:7.4f}")
    print(f"Mosaicos (verde=TP, rojo=FP, azul=FN): {dir_vis}/")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelos = {
        'TuSimple FT (anterior)': cargar_ufld2(
            os.path.join(DIR_RAIZ, 'saved_models', 'ufld_v2_carla_roi30.pth'), device
        ),
        'ImageNet 100ep (nuevo)': cargar_ufld2(
            os.path.join(DIR_RAIZ, 'saved_models', 'ufld_v2_carla_roi30_imagenet.pth'), device
        ),
    }
    for esc in ['eval_dataset_town04_clear', 'eval_dataset_town05_wet']:
        evaluar_escenario(esc, modelos, device)


if __name__ == '__main__':
    main()
