import os
import gc
import sys
import time
import math
import random
import queue
import shutil
import argparse
import carla
import cv2
import numpy as np

DIR_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DIR_DATASET = os.path.join(DIR_RAIZ, 'dataset')
DIR_BACKUP = os.path.join(DIR_RAIZ, 'dataset_755_backup')

ESCENARIOS = [
    ('Town04', 'ClearNoon', carla.WeatherParameters.ClearNoon, 500),
    ('Town04', 'WetNoon', carla.WeatherParameters.WetNoon, 500),
    ('Town05', 'HardRainNoon', carla.WeatherParameters.HardRainNoon, 500),
    ('Town03_Opt', 'ClearSunset', carla.WeatherParameters.ClearSunset, 500),
    ('Town10HD_Opt', 'WetSunset', carla.WeatherParameters.WetSunset, 500),
]

TICKS_ENTRE_CAPTURAS = 10


def configurar_mundo_sincrono(client, world, map_name):
    # Asegurar modo asíncrono antes de cambiar de mapa para evitar deadlocks en load_world()
    try:
        prev_settings = world.get_settings()
        if prev_settings.synchronous_mode:
            prev_settings.synchronous_mode = False
            prev_settings.fixed_delta_seconds = None
            world.apply_settings(prev_settings)
        tm_prev = client.get_trafficmanager(8000)
        tm_prev.set_synchronous_mode(False)
    except Exception:
        pass

    if not world.get_map().name.endswith(map_name):
        print(f"\n[CARLA] Cargando mapa {map_name}...")
        world = client.load_world(map_name)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    world.tick()
    return world, tm


def vaciar_cola(q):
    while not q.empty():
        try:
            item = q.get_nowait()
            del item
        except queue.Empty:
            break


def limpiar_actores(client, world, sensores, vehiculos, colas):
    for s in sensores:
        if s is not None:
            try:
                if s.is_alive:
                    s.stop()
            except RuntimeError:
                pass

    for q in colas:
        vaciar_cola(q)
    gc.collect()

    batch = []
    for actor in list(sensores) + list(vehiculos):
        if actor is not None:
            try:
                if actor.is_alive:
                    batch.append(carla.command.DestroyActor(actor.id))
            except RuntimeError:
                pass

    if batch:
        client.apply_batch(batch)

    try:
        world.tick()
    except RuntimeError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--un-bloque', action='store_true', help='Ejecuta solo el siguiente bloque pendiente y sale')
    args = parser.parse_args()

    if os.path.exists(DIR_DATASET) and not os.path.exists(DIR_BACKUP):
        print(f"Respaldando dataset anterior en {DIR_BACKUP}...")
        shutil.move(DIR_DATASET, DIR_BACKUP)

    dir_rgb = os.path.join(DIR_DATASET, 'rgb')
    dir_sem = os.path.join(DIR_DATASET, 'semantic')
    os.makedirs(dir_rgb, exist_ok=True)
    os.makedirs(dir_sem, exist_ok=True)

    existentes = len([f for f in os.listdir(dir_rgb) if f.endswith('.png')])
    indice_global = existentes
    if existentes > 0:
        print(f"Reanudando captura desde {existentes} muestras existentes...")

    client = carla.Client('localhost', 2000)
    client.set_timeout(120.0)
    world = client.get_world()
    original_settings = world.get_settings()

    t_inicio_total = time.time()
    acumulado_objetivo = 0

    try:
        for map_name, clima_nombre, clima_preset, objetivo_frames in ESCENARIOS:
            inicio_bloque = acumulado_objetivo
            acumulado_objetivo += objetivo_frames

            if indice_global >= acumulado_objetivo:
                print(f"=== Saltando {map_name} ({clima_nombre}): ya completado ===")
                continue

            ya_capturados_bloque = max(0, indice_global - inicio_bloque)
            faltan = objetivo_frames - ya_capturados_bloque

            world, tm = configurar_mundo_sincrono(client, world, map_name)
            world.set_weather(clima_preset)

            bp_lib = world.get_blueprint_library()
            bp_veh = bp_lib.filter('model3')[0]
            spawns = world.get_map().get_spawn_points()

            vehiculo = None
            while vehiculo is None:
                vehiculo = world.try_spawn_actor(bp_veh, random.choice(spawns))
            vehiculo.set_autopilot(True, tm.get_port())
            tm.ignore_lights_percentage(vehiculo, 100.0)

            cam_transform = carla.Transform(
                carla.Location(x=2.0, z=1.5),
                carla.Rotation(pitch=-15)
            )

            bp_rgb = bp_lib.find('sensor.camera.rgb')
            bp_rgb.set_attribute('image_size_x', '800')
            bp_rgb.set_attribute('image_size_y', '600')
            bp_rgb.set_attribute('fov', '90')

            bp_sem = bp_lib.find('sensor.camera.semantic_segmentation')
            bp_sem.set_attribute('image_size_x', '800')
            bp_sem.set_attribute('image_size_y', '600')
            bp_sem.set_attribute('fov', '90')

            cam_rgb = world.spawn_actor(bp_rgb, cam_transform, attach_to=vehiculo)
            cam_sem = world.spawn_actor(bp_sem, cam_transform, attach_to=vehiculo)

            q_rgb = queue.Queue()
            q_sem = queue.Queue()
            cam_rgb.listen(q_rgb.put)
            cam_sem.listen(q_sem.put)

            for _ in range(25):
                world.tick()
                r0 = q_rgb.get()
                s0 = q_sem.get()
                del r0, s0

            capturados = ya_capturados_bloque
            ticks_escenario = 0
            ticks_parado = 0
            print(f"=== Capturando {faltan} muestras restantes en {map_name} ({clima_nombre}) ===")

            while capturados < objetivo_frames:
                world.tick()
                ticks_escenario += 1

                img_rgb_raw = q_rgb.get()
                img_sem_raw = q_sem.get()

                if not vehiculo.is_alive:
                    del img_rgb_raw, img_sem_raw
                    break

                vel = vehiculo.get_velocity()
                rapidez = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                if rapidez < 0.5:
                    ticks_parado += 1
                    if ticks_parado > 30:
                        vehiculo.set_transform(random.choice(spawns))
                        ticks_parado = 0
                        del img_rgb_raw, img_sem_raw
                        continue
                else:
                    ticks_parado = 0

                if ticks_escenario % TICKS_ENTRE_CAPTURAS != 0 or img_rgb_raw.frame != img_sem_raw.frame:
                    del img_rgb_raw, img_sem_raw
                    continue

                arr_rgb = np.frombuffer(img_rgb_raw.raw_data, dtype=np.uint8).reshape((600, 800, 4))[:, :, :3].copy()

                img_sem_raw.convert(carla.ColorConverter.CityScapesPalette)
                arr_sem = np.frombuffer(img_sem_raw.raw_data, dtype=np.uint8).reshape((600, 800, 4))[:, :, :3].copy()

                del img_rgb_raw, img_sem_raw

                nombre_archivo = f"{indice_global:06d}.png"
                cv2.imwrite(os.path.join(dir_rgb, nombre_archivo), arr_rgb)
                cv2.imwrite(os.path.join(dir_sem, nombre_archivo), arr_sem)

                capturados += 1
                indice_global += 1

                if capturados % 100 == 0:
                    print(f"  [{map_name} | {clima_nombre}] {capturados}/{objetivo_frames} (Total: {indice_global}/2500)")

            limpiar_actores(client, world, [cam_rgb, cam_sem], [vehiculo], [q_rgb, q_sem])

            if args.un_bloque:
                break

    except KeyboardInterrupt:
        print("\n[!] Captura interrumpida por el usuario.")
    finally:
        try:
            world = client.get_world()
            world.apply_settings(original_settings)
        except Exception:
            pass

    dt_min = (time.time() - t_inicio_total) / 60.0
    print(f"Bloque finalizado: {indice_global}/2500 pares en {DIR_DATASET}/ ({dt_min:.1f} min)")
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
