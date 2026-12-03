import os
import json
import numpy as np

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DIR_OUT = os.path.join(DIR_RAIZ, 'tusimple_carla')
H_SAMPLES = np.arange(160, 720, 10)


def calc_k(line):
    line_x = line[::2]
    line_y = line[1::2]
    length = np.sqrt((line_x[0] - line_x[-1]) ** 2 + (line_y[0] - line_y[-1]) ** 2)
    if length < 90:
        return -10.0
    if np.std(line_x) < 1.0:
        return float(np.pi / 2.0)
    p = np.polyfit(line_x, line_y, deg=1)
    return float(np.arctan(p[0]))


def main():
    ruta_json = os.path.join(DIR_OUT, 'label_data_0313.json')
    if not os.path.exists(ruta_json):
        print(f"[!] No existe {ruta_json}. Ejecuta primero prepare_tusimple_dataset.py")
        return

    registros = [json.loads(line) for line in open(ruta_json, 'r', encoding='utf-8')]
    cache_dict = {}
    ruta_gt = os.path.join(DIR_OUT, 'train_gt.txt')

    with open(ruta_gt, 'w', encoding='utf-8') as f_gt:
        for reg in registros:
            raw_file = reg['raw_file'].lstrip('/')
            h_samp = np.array(reg['h_samples'])
            lanes = np.array(reg['lanes'])

            lines = []
            for lane in lanes:
                valid = lane != -2
                if np.sum(valid) < 2:
                    continue
                pts = np.empty(np.sum(valid) * 2, dtype=np.float32)
                pts[0::2] = lane[valid]
                pts[1::2] = h_samp[valid]
                lines.append(pts)

            ks = np.array([calc_k(l) for l in lines])
            k_neg = np.sort(ks[(ks < 0) & (ks != -10.0)])
            k_pos = np.sort(ks[(ks > 0) & (ks != -10.0)])

            all_points = np.zeros((4, 56, 2), dtype=np.float32)
            all_points[:, :, 1] = np.tile(H_SAMPLES, (4, 1))
            all_points[:, :, 0] = -99999.0
            bin_label = [0, 0, 0, 0]

            def asignar_carril(slot_idx, k_val):
                w_lane = np.where(ks == k_val)[0][0]
                xx = lines[w_lane][0::2]
                yy = ((lines[w_lane][1::2] - 160) / 10).astype(int)
                valid_idx = (yy >= 0) & (yy < 56)
                all_points[slot_idx, yy[valid_idx], 0] = xx[valid_idx]
                bin_label[slot_idx] = 1

            if len(k_neg) == 1:
                asignar_carril(1, k_neg[0])
            elif len(k_neg) >= 2:
                asignar_carril(0, k_neg[1])
                asignar_carril(1, k_neg[0])

            if len(k_pos) == 1:
                asignar_carril(2, k_pos[0])
            elif len(k_pos) == 2:
                asignar_carril(2, k_pos[1])
                asignar_carril(3, k_pos[0])
            elif len(k_pos) > 2:
                asignar_carril(2, k_pos[-1])
                asignar_carril(3, k_pos[-2])

            if sum(bin_label) == 0:
                continue

            cache_dict[raw_file] = all_points.tolist()
            f_gt.write(f"{raw_file} /seg_dummy.png {' '.join(map(str, bin_label))}\n")

    ruta_cache = os.path.join(DIR_OUT, 'tusimple_anno_cache.json')
    with open(ruta_cache, 'w', encoding='utf-8') as f_cache:
        json.dump(cache_dict, f_cache)

    print(f"Caché UFLD v2 generada: {len(cache_dict)} muestras en {ruta_cache}")


if __name__ == '__main__':
    main()
