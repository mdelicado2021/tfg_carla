#!/bin/bash

MAP_ARG=""
if [ -n "$1" ]; then
    MAP_ARG="/Game/Carla/Maps/$1"
fi

echo "Lanzando CARLA 0.9.16 OffScreen ${1:+[Mapa: $1]}..."

docker run --rm -it \
    --runtime=nvidia \
    --net=host \
    --user=$(id -u):$(id -g) \
    --env=DISPLAY= \
    --env=NVIDIA_VISIBLE_DEVICES=all \
    --env=NVIDIA_DRIVER_CAPABILITIES=all \
    carlasim/carla:0.9.16 bash CarlaUE4.sh $MAP_ARG -vulkan -RenderOffScreen -nosound -quality-level=Low -ResX=160 -ResY=120 -benchmark -fps=30
