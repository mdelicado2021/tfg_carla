#!/bin/bash

echo "Deteniendo y eliminando contenedores de CARLA..."
CONTENEDORES=$(docker ps -aq --filter ancestor=carlasim/carla:0.9.16)
if [ -n "$CONTENEDORES" ]; then
    docker rm -f $CONTENEDORES 2>/dev/null
fi

echo "Limpiando procesos zombies de Unreal Engine en el host..."
sudo killall -9 CarlaUE4-Linux-Shipping 2>/dev/null

echo "Reiniciando el servicio de Docker para liberar mapeos de red..."
sudo systemctl restart docker

echo "¡Hecho! Contenedores eliminados y puertos 2000 y 2001 liberados."
