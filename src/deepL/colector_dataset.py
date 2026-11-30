import argparse
import math
import os
import queue
import random
import carla

CLIMAS_PREDEFINIDOS = {
    'ClearNoon': carla.WeatherParameters.ClearNoon,
    'CloudyNoon': carla.WeatherParameters.CloudyNoon,
    'WetNoon': carla.WeatherParameters.WetNoon,
    'WetSunset': carla.WeatherParameters.WetSunset,
    'SoftRainNoon': carla.WeatherParameters.SoftRainNoon,
    'MidRainSunset': carla.WeatherParameters.MidRainSunset,
}


def main():
    parser = argparse.ArgumentParser(description="Colector multiescenario sincronizado para CARLA")
    parser.add_argument('--map', type=str, default='Town03', help='Mapa de CARLA (ej. Town03, Town04, Town05)')
    parser.add_argument('--weather', type=str, default='CloudyNoon', choices=list(CLIMAS_PREDEFINIDOS.keys()))
    parser.add_argument('--prefix', type=str, default='t03_cloudy', help='Prefijo para no sobrescribir capturas previas')
    parser.add_argument('--count', type=int, default=250, help='Número de pares RGB+Semántica a capturar')
    args = parser.parse_args()

    os.makedirs('dataset/rgb', exist_ok=True)
    os.makedirs('dataset/semantic', exist_ok=True)

    vehiculo = None
    cam_rgb = None
    cam_sem = None
    original_settings = None
    world = None

    try:
        print(f"Conectando con CARLA -> Mapa: {args.map} | Clima: {args.weather} | Objetivo: {args.count} fotos...")
        client = carla.Client('localhost', 2000)
        client.set_timeout(120.0)
        world = client.get_world()

        if not world.get_map().name.endswith(args.map):
            print(f"Cargando mapa {args.map}...")
            world = client.load_world(args.map)

        world.set_weather(CLIMAS_PREDEFINIDOS[args.weather])

        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager(8000)
        traffic_manager.set_synchronous_mode(True)

        blueprint_library = world.get_blueprint_library()
        modelo_coche = blueprint_library.filter('model3')[0]
        spawn_points = world.get_map().get_spawn_points()

        vehiculo = world.spawn_actor(modelo_coche, random.choice(spawn_points))
        vehiculo.set_autopilot(True, traffic_manager.get_port())

        bp_rgb = blueprint_library.find('sensor.camera.rgb')
        bp_rgb.set_attribute('image_size_x', '800')
        bp_rgb.set_attribute('image_size_y', '600')
        bp_rgb.set_attribute('fov', '90')

        bp_sem = blueprint_library.find('sensor.camera.semantic_segmentation')
        bp_sem.set_attribute('image_size_x', '800')
        bp_sem.set_attribute('image_size_y', '600')
        bp_sem.set_attribute('fov', '90')

        transform = carla.Transform(carla.Location(x=2.0, z=1.5), carla.Rotation(pitch=-15))
        cam_rgb = world.spawn_actor(bp_rgb, transform, attach_to=vehiculo)
        cam_sem = world.spawn_actor(bp_sem, transform, attach_to=vehiculo)

        q_rgb = queue.Queue()
        q_sem = queue.Queue()
        cam_rgb.listen(q_rgb.put)
        cam_sem.listen(q_sem.put)

        # Estabilizar física inicial
        for _ in range(15):
            world.tick()
            q_rgb.get()
            q_sem.get()

        guardadas = 0
        ultima_loc = None

        while guardadas < args.count:
            world.tick()
            img_rgb = q_rgb.get()
            img_sem = q_sem.get()

            if img_rgb.frame != img_sem.frame:
                continue

            loc_actual = vehiculo.get_location()
            if ultima_loc is not None:
                dist = math.sqrt(
                    (loc_actual.x - ultima_loc.x) ** 2 +
                    (loc_actual.y - ultima_loc.y) ** 2
                )
                # Evitar guardar fotogramas repetidos si el coche está parado en un semáforo
                if dist < 0.8:
                    continue

            ultima_loc = loc_actual
            guardadas += 1
            nombre = f"{args.prefix}_{guardadas:05d}.png"
            img_rgb.save_to_disk(os.path.join('dataset', 'rgb', nombre))
            img_sem.save_to_disk(
                os.path.join('dataset', 'semantic', nombre),
                carla.ColorConverter.CityScapesPalette
            )

            if guardadas % 50 == 0 or guardadas == args.count:
                print(f"  Capturadas {guardadas}/{args.count} imágenes ({nombre})")

    except KeyboardInterrupt:
        print("\nGrabación interrumpida manualmente.")
    finally:
        if cam_rgb is not None:
            cam_rgb.stop()
            cam_rgb.destroy()
        if cam_sem is not None:
            cam_sem.stop()
            cam_sem.destroy()
        if vehiculo is not None:
            vehiculo.destroy()
        if world is not None and original_settings is not None:
            world.apply_settings(original_settings)
        print("Limpieza completada.")


if __name__ == '__main__':
    main()