import os
import json
import cv2
import numpy as np

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_RGB_SRC = os.path.join(DIR_RAIZ, 'dataset', 'rgb')
DIR_SEM_SRC = os.path.join(DIR_RAIZ, 'dataset', 'semantic')
DIR_OUT = os.path.join(DIR_RAIZ, 'tusimple_carla')

# Rejilla vertical estándar del benchmark TuSimple (56 filas sobre 1280x720)
H_SAMPLES = list(range(20, 692, 12))  # 56 filas cubriendo todo el ROI 30% (y=20..680)
W_TUSIMPLE, H_TUSIMPLE = 1280, 720


def extraer_carriles_tusimple(img_sem_bgr):
    """Convierte una máscara semántica de CARLA en listas de coordenadas X estilo TuSimple."""
    img_sem_rgb = cv2.cvtColor(img_sem_bgr, cv2.COLOR_BGR2RGB)
    mask = cv2.inRange(img_sem_rgb, np.array([150, 230, 45]), np.array([160, 240, 55]))
    mask_720 = cv2.resize(mask, (W_TUSIMPLE, H_TUSIMPLE), interpolation=cv2.INTER_NEAREST)

    # Cierre morfológico vertical para unir los tramos de líneas discontinuas
    kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 35))
    mask_unida = cv2.morphologyEx(mask_720, cv2.MORPH_CLOSE, kernel_vertical)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_unida)

    carriles_candidatos = []
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        ancho = stats[label_id, cv2.CC_STAT_WIDTH]
        alto = stats[label_id, cv2.CC_STAT_HEIGHT]
        if area < 450 or alto < 70 or alto < ancho * 0.35:
            continue

        xs_por_fila = []
        puntos_validos = 0
        for y in H_SAMPLES:
            cols = np.where(labels[y, :] == label_id)[0]
            if len(cols) > 0:
                xs_por_fila.append(int(np.median(cols)))
                puntos_validos += 1
            else:
                xs_por_fila.append(-2)

        if puntos_validos >= 8:
            x_medio = np.mean([x for x in xs_por_fila if x != -2])
            carriles_candidatos.append((x_medio, xs_por_fila))

    # Ordenar de izquierda a derecha y conservar hasta 4 carriles principales
    carriles_candidatos.sort(key=lambda item: item[0])
    return [c[1] for c in carriles_candidatos[:4]]


def main():
    if not os.path.exists(DIR_RGB_SRC):
        print(f"[!] No se encontró {DIR_RGB_SRC}")
        return

    dir_clips = os.path.join(DIR_OUT, 'clips', '0001')
    os.makedirs(dir_clips, exist_ok=True)

    imagenes = sorted(os.listdir(DIR_RGB_SRC))
    ruta_json = os.path.join(DIR_OUT, 'label_data_0313.json')
    ruta_train_gt = os.path.join(DIR_OUT, 'train_gt.txt')

    validas = 0
    with open(ruta_json, 'w') as f_json, open(ruta_train_gt, 'w') as f_txt:
        for idx, nombre in enumerate(imagenes):
            img_bgr = cv2.imread(os.path.join(DIR_RGB_SRC, nombre))
            img_sem = cv2.imread(os.path.join(DIR_SEM_SRC, nombre))
            if img_bgr is None or img_sem is None:
                continue

            y_start = int(img_bgr.shape[0] * 0.30)  # Recorte 30% superior (y=180..600 -> 800x420)
            img_bgr = img_bgr[y_start:, :, :]
            img_sem = img_sem[y_start:, :, :]

            lanes = extraer_carriles_tusimple(img_sem)
            if not lanes:
                continue

            img_720 = cv2.resize(img_bgr, (W_TUSIMPLE, H_TUSIMPLE))
            subcarpeta = f"{idx:05d}"
            dir_frame = os.path.join(dir_clips, subcarpeta)
            os.makedirs(dir_frame, exist_ok=True)

            rel_img_path = f"clips/0001/{subcarpeta}/20.jpg"
            cv2.imwrite(os.path.join(DIR_OUT, rel_img_path), img_720)

            registro = {
                "lanes": lanes,
                "h_samples": H_SAMPLES,
                "raw_file": rel_img_path
            }
            f_json.write(json.dumps(registro) + "\n")

            # Formato train_gt.txt requerido por UFLD: ruta_img ruta_seg_dummy exist_1 exist_2 exist_3 exist_4
            exist = [1 if i < len(lanes) else 0 for i in range(4)]
            f_txt.write(f"/{rel_img_path} /seg_dummy.png {exist[0]} {exist[1]} {exist[2]} {exist[3]}\n")

            # Guardar muestra visual de control con la primera imagen válida
            if validas == 0:
                vis = img_720.copy()
                colores = [(0, 255, 0), (0, 255, 255), (255, 0, 255), (255, 200, 0)]
                for i, lane in enumerate(lanes):
                    for x, y in zip(lane, H_SAMPLES):
                        if x != -2:
                            cv2.circle(vis, (x, y), 5, colores[i % 4], -1)
                cv2.imwrite(os.path.join(DIR_OUT, 'verificacion_tusimple.jpg'), vis)

            validas += 1

    print(f"Conversión completada: {validas}/{len(imagenes)} imágenes exportadas en {DIR_OUT}/")
    print(f"Comprueba visualmente las etiquetas en: {os.path.join(DIR_OUT, 'verificacion_tusimple.jpg')}")


if __name__ == '__main__':
    main()