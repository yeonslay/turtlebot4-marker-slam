FROM ros:jazzy-ros-base
SHELL ["/bin/bash", "-c"]
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions python3-numpy python3-scipy python3-opencv \
    python3-yaml python3-pytest python3-pip python3-matplotlib mesa-utils libegl1 libgl1 \
    ros-jazzy-turtlebot4-simulator ros-jazzy-turtlebot4-navigation \
    ros-jazzy-turtlebot4-desktop ros-jazzy-cv-bridge ros-jazzy-message-filters \
    ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox ros-jazzy-ros-gz \
    && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
ENV CUDA_VISIBLE_DEVICES=0
ENV ROS_DOMAIN_ID=85
ENV ROS_LOCALHOST_ONLY=0
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
