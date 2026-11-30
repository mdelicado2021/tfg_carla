#!/bin/bash

echo "Lanzando CARLA 0.9.16 en modo OffScreen con Renderizado Vulkan (Optimizado)..."

docker run --rm -it \
    --runtime=nvidia \
    --net=host \
    --user=$(id -u):$(id -g) \
    --env=DISPLAY= \
    --env=NVIDIA_VISIBLE_DEVICES=all \
    --env=NVIDIA_DRIVER_CAPABILITIES=all \
    carlasim/carla:0.9.16 bash CarlaUE4.sh -vulkan -RenderOffScreen -nosound -quality-level=Low -ResX=320 -ResY=240 -benchmark -fps=30
