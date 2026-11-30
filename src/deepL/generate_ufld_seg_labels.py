import os
import json
import cv2
import numpy as np

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_TUSIMPLE = os.path.join(DIR_RAIZ, 'tusimple_carla')
RUTA_JSON = os.path.join(DIR_TUSIMPLE, 'label_data_0313.json')
RUTA_TRAIN_GT = os.path.join(DIR_TUSIMPLE, 'train_gt.txt')


def main():
    if not os.path.exists(RUTA_JSON):
        print(f"[!] No se encontró {RUTA_JSON}")
        return

    lineas_gt = []
    procesadas = 0

    with open(RUTA_JSON, 'r') as f:
        for linea in f:
            dato = json.loads(linea.strip())
            raw_file = dato['raw_file']          # clips/0001/00000/20.jpg
            lanes = dato['lanes']
            h_samples = dato['h_samples']

            rel_seg_path = raw_file.replace('clips/', 'seg_label/').replace('.jpg', '.png')
            abs_seg_path = os.path.join(DIR_TUSIMPLE, rel_seg_path)
            os.makedirs(os.path.dirname(abs_seg_path), exist_ok=True)

            # Lienzo negro 1280x720 donde el carril i se pinta con valor de píxel i+1 (1..4)
            seg_mask = np.zeros((720, 1280), dtype=np.uint8)
            exist = [0, 0, 0, 0]

            for idx, lane in enumerate(lanes[:4]):
                pts = [(x, y) for x, y in zip(lane, h_samples) if x >= 0]
                if len(pts) > 1:
                    pts_np = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(seg_mask, [pts_np], isClosed=False, color=idx + 1, thickness=16)
                    exist[idx] = 1

            cv2.imwrite(abs_seg_path, seg_mask)
            lineas_gt.append(f"/{raw_file} /{rel_seg_path} {exist[0]} {exist[1]} {exist[2]} {exist[3]}\n")
            procesadas += 1

    with open(RUTA_TRAIN_GT, 'w') as f_out:
        f_out.writelines(lineas_gt)

    print(f"Generadas {procesadas} máscaras seg_label y actualizado train_gt.txt.")


if __name__ == '__main__':
    main()