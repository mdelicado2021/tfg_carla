import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import types
import argparse
import carla
import random
import pygame
import numpy as np
import cv2
import torch
import math
import queue
import rclpy
from sensor_msgs.msg import PointCloud2, PointField
import signal
import time

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_UFLD2 = os.path.join(DIR_RAIZ, 'src', 'external', 'Ultra-Fast-Lane-Detection-v2')
sys.path.insert(0, DIR_UFLD2)

# Evitar dependencias opcionales de DALI/pathspec/tensorboard al importar model_culane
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

parser = argparse.ArgumentParser(description="Inferencia en tiempo real UFLD v2 en CARLA")
parser.add_argument('--cpu', action='store_true', help='Forzar ejecución en CPU para benchmark de latencia')
parser.add_argument('--weights', type=str, default='saved_models/ufld_v2_carla_roi30.pth', help='Ruta al archivo .pth')
parser.add_argument('--no-save', action='store_true', help='No sobrescribir los registros de latencia en times/')
args = parser.parse_args()

device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
etiqueta_dev = "GPU" if device.type == 'cuda' else "CPU"
print(f"Cargando modelo UFLD v2 (ResNet-18 Hybrid Anchors) en {etiqueta_dev}...")

NUM_ROW = 56
NUM_COL = 41
NUM_CELL_ROW = 100
NUM_CELL_COL = 100
TRAIN_W = 800
TRAIN_H = 320
CROP_RATIO = 1.0

ROW_ANCHOR = np.linspace(20, 680, NUM_ROW) / 720.0
COL_ANCHOR = np.linspace(0, 1, NUM_COL)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

modelo = parsingNet(
    pretrained=False,
    backbone='18',
    num_grid_row=NUM_CELL_ROW,
    num_cls_row=NUM_ROW,
    num_grid_col=NUM_CELL_COL,
    num_cls_col=NUM_COL,
    num_lane_on_row=4,
    num_lane_on_col=4,
    use_aux=False,
    input_height=TRAIN_H,
    input_width=TRAIN_W,
    fc_norm=False
)

ruta_pesos = args.weights if os.path.isabs(args.weights) else os.path.join(DIR_RAIZ, args.weights)
ckpt = torch.load(ruta_pesos, map_location='cpu', weights_only=False)
state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}
modelo.load_state_dict(state_dict, strict=True)
modelo.eval()
if device.type == 'cuda':
    modelo = modelo.half()
    torch.backends.cudnn.benchmark = False
    torch.cuda.empty_cache()
modelo = modelo.to(device)

historial_tiempos = []


def pred2coords(pred, local_width=1, orig_w=800, orig_h=600):
    _, num_grid_row, num_cls_row, _ = pred['loc_row'].shape
    _, num_grid_col, num_cls_col, _ = pred['loc_col'].shape

    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()

    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()

    loc_row = pred['loc_row'].float().cpu()
    loc_col = pred['loc_col'].float().cpu()

    coords = []
    # Carriles internos (1, 2) por anclas de fila; exteriores (0, 3) por anclas de columna
    for i in [1, 2]:
        tmp = []
        if valid_row[0, :, i].sum() > num_cls_row / 4:
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    lo = max(0, int(max_indices_row[0, k, i]) - local_width)
                    hi = min(num_grid_row - 1, int(max_indices_row[0, k, i]) + local_width)
                    all_ind = torch.arange(lo, hi + 1)
                    probs = torch.softmax(loc_row[0, all_ind, k, i], dim=0)
                    out_tmp = (probs * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * orig_w
                    tmp.append((int(out_tmp), int(ROW_ANCHOR[k] * orig_h)))
            if len(tmp) >= 2:
                coords.append(tmp)

    for i in [0, 3]:
        tmp = []
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    lo = max(0, int(max_indices_col[0, k, i]) - local_width)
                    hi = min(num_grid_col - 1, int(max_indices_col[0, k, i]) + local_width)
                    all_ind = torch.arange(lo, hi + 1)
                    probs = torch.softmax(loc_col[0, all_ind, k, i], dim=0)
                    out_tmp = (probs * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_col - 1) * orig_h
                    tmp.append((int(COL_ANCHOR[k] * orig_w), int(out_tmp)))
            if len(tmp) >= 2:
                coords.append(tmp)

    return coords


def empaquetar_pointcloud2(puntos_3d, frame_id="carla_camera"):
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(puntos_3d)
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = np.asarray(puntos_3d, dtype=np.float32).tobytes()
    return msg


def construir_matriz_intrinseca(width, height, fov):
    k = np.identity(3)
    f = width / (2.0 * math.tan(fov * math.pi / 360.0))
    k[0, 0] = f
    k[1, 1] = f
    k[0, 2] = width / 2.0
    k[1, 2] = height / 2.0
    return k


def procesar_camara(img_rgb, profundidad_metros, K):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_inicio = time.perf_counter()

    # 1. Preprocesado idéntico al entrenamiento (recorte 30% superior -> 800x420 -> 800x320)
    h_orig, w_orig = img_rgb.shape[:2]
    y_start = int(h_orig * 0.30)
    img_roi = img_rgb[y_start:, :, :]

    resize_h = int(TRAIN_H / CROP_RATIO)
    img_res = cv2.resize(img_roi, (TRAIN_W, resize_h))
    img_crop = img_res[resize_h - TRAIN_H:, :, :].astype(np.float32) / 255.0
    img_norm = (img_crop - MEAN) / STD
    img_tensor = torch.from_numpy(img_norm.transpose((2, 0, 1))).unsqueeze(0).to(device)
    if device.type == 'cuda':
        img_tensor = img_tensor.half()

    with torch.no_grad():
        pred = modelo(img_tensor)

    carriles = pred2coords(pred, local_width=1, orig_w=w_orig, orig_h=h_orig - y_start)

    mascara_np = np.zeros((h_orig, w_orig), dtype=np.uint8)
    for lane in carriles:
        pts = np.array([(x, y + y_start) for (x, y) in lane], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(mascara_np, [pts], isClosed=False, color=1, thickness=6)

    # 2. Proyección 3D
    v, u = np.where(mascara_np == 1)
    puntos_3d = []
    if len(u) > 0:
        Z = profundidad_metros[v, u]
        mascara_distancia = (Z > 1.0) & (Z < 50.0)
        u_validos = u[mascara_distancia]
        v_validos = v[mascara_distancia]
        Z_validos = Z[mascara_distancia]

        X = (u_validos - K[0, 2]) * Z_validos / K[0, 0]
        Y = (v_validos - K[1, 2]) * Z_validos / K[1, 1]
        puntos_3d = np.column_stack((Z_validos, -X, -Y))

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_fin = time.perf_counter()

    tiempo_ms = (t_fin - t_inicio) * 1000.0
    historial_tiempos.append(tiempo_ms)
    print(f"Latencia Percepción (UFLD v2 {etiqueta_dev}): {tiempo_ms:.2f} ms")

    lienzo_prediccion = np.zeros_like(img_rgb)
    lienzo_prediccion[mascara_np == 1] = [0, 255, 0]
    resultado_final = cv2.addWeighted(img_rgb, 1, lienzo_prediccion, 0.4, 0)

    return puntos_3d, resultado_final


def callback_rgb(imagen_raw, cola):
    array = np.frombuffer(imagen_raw.raw_data, dtype=np.dtype("uint8"))
    array = np.reshape(array, (imagen_raw.height, imagen_raw.width, 4))
    img_rgb = array[:, :, :3][:, :, ::-1].copy()
    cola.put((imagen_raw.frame, img_rgb))


def callback_depth(imagen_raw, cola):
    array = np.frombuffer(imagen_raw.raw_data, dtype=np.dtype("uint8"))
    array = np.reshape(array, (imagen_raw.height, imagen_raw.width, 4))
    B = array[:, :, 0].astype(np.float32)
    G = array[:, :, 1].astype(np.float32)
    R = array[:, :, 2].astype(np.float32)
    normalized = (R + G * 256.0 + B * 256.0 * 256.0) / (256.0 * 256.0 * 256.0 - 1.0)
    profundidad_metros = 1000.0 * normalized
    cola.put((imagen_raw.frame, profundidad_metros))


def main():
    pygame.init()
    pantalla = pygame.display.set_mode((1600, 600))
    pygame.display.set_caption(f"CARLA - Inferencia UFLD v2 ({etiqueta_dev}) 3D y ROS2")

    rclpy.init()
    nodo_ros = rclpy.create_node('carla_lane_detector_ufld_v2')
    pub_nube = nodo_ros.create_publisher(PointCloud2, '/carla/carriles_3d', 10)

    vehiculo = None
    camara_frontal = None
    camara_depth = None
    original_settings = None
    world = None

    try:
        print("Conectando con CARLA...")
        client = carla.Client('localhost', 2000)
        client.set_timeout(120.0)
        map_name = 'Town04'
        world = client.get_world()

        if not world.get_map().name.endswith(map_name):
            print(f"Cargando el mapa {map_name}...")
            world = client.load_world(map_name)

        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager(8000)
        traffic_manager.set_synchronous_mode(True)

        blueprint_library = world.get_blueprint_library()
        modelo_coche = blueprint_library.filter('model3')[0]
        puntos_spawn = world.get_map().get_spawn_points()

        vehiculo = world.spawn_actor(modelo_coche, random.choice(puntos_spawn))
        vehiculo.set_autopilot(True, traffic_manager.get_port())

        bp_camara = blueprint_library.find('sensor.camera.rgb')
        bp_camara.set_attribute('image_size_x', '800')
        bp_camara.set_attribute('image_size_y', '600')
        bp_camara.set_attribute('fov', '90')

        transform_frontal = carla.Transform(carla.Location(x=2.0, z=1.5), carla.Rotation(pitch=-15))
        camara_frontal = world.spawn_actor(bp_camara, transform_frontal, attach_to=vehiculo)

        bp_depth = blueprint_library.find('sensor.camera.depth')
        bp_depth.set_attribute('image_size_x', '800')
        bp_depth.set_attribute('image_size_y', '600')
        bp_depth.set_attribute('fov', '90')

        camara_depth = world.spawn_actor(bp_depth, transform_frontal, attach_to=vehiculo)

        matriz_K = construir_matriz_intrinseca(800, 600, 90)

        image_queue_rgb = queue.Queue()
        image_queue_depth = queue.Queue()

        camara_frontal.listen(lambda image: callback_rgb(image, image_queue_rgb))
        camara_depth.listen(lambda image: callback_depth(image, image_queue_depth))

        running = True

        def manejador_senales(sig, frame):
            nonlocal running
            running = False

        signal.signal(signal.SIGINT, manejador_senales)

        while running:
            world.tick()
            if len(historial_tiempos) >= 100:
                print("Límite de 100 fotogramas alcanzado. Guardando resultados...")
                running = False

            frame_rgb, img_rgb = image_queue_rgb.get()
            frame_depth, profundidad_metros = image_queue_depth.get()

            if frame_rgb == frame_depth:
                puntos_3d, resultado_final = procesar_camara(img_rgb, profundidad_metros, matriz_K)
                if puntos_3d is not None and len(puntos_3d) > 0:
                    pub_nube.publish(empaquetar_pointcloud2(puntos_3d))

                pantalla.blit(pygame.surfarray.make_surface(img_rgb.swapaxes(0, 1)), (0, 0))
                pantalla.blit(pygame.surfarray.make_surface(resultado_final.swapaxes(0, 1)), (800, 0))

            rclpy.spin_once(nodo_ros, timeout_sec=0)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            pygame.display.flip()

    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_save and len(historial_tiempos) > 0:
            path_dir = os.path.join(DIR_RAIZ, 'times')
            os.makedirs(path_dir, exist_ok=True)
            sufijo = 'gpu' if device.type == 'cuda' else 'cpu'
            path_file = os.path.join(path_dir, f'ufld_v2_{sufijo}_times.txt')
            np.savetxt(path_file, historial_tiempos)
            print(f"Tiempos guardados en: {path_file}")

        if camara_frontal is not None:
            camara_frontal.stop()
            camara_frontal.destroy()
        if camara_depth is not None:
            camara_depth.stop()
            camara_depth.destroy()
        if vehiculo is not None:
            vehiculo.destroy()
        if world is not None and original_settings is not None:
            world.tick()
            world.apply_settings(original_settings)

        pygame.quit()
        if rclpy.ok():
            nodo_ros.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()