FROM osrf/ros:humble-desktop

# Variabili d'ambiente per evitare blocchi interattivi
ENV DEBIAN_FRONTEND=noninteractive
ENV DISPLAY=:0
ENV HOME=/home/user
ENV ROS_DISTRO=humble

# Installazione dei pacchetti fondamentali per la Tesi (KDL, Gazebo, OpenCV, ArUco, ros2_control)
RUN apt-get update && apt-get install -y \
    # Cinematica e KDL (Orocos) per CLIK
    ros-humble-kdl-parser \
    ros-humble-orocos-kdl-vendor \
    liborocos-kdl-dev \
    python3-pykdl \
    # Visione, OpenCV e Marker ArUco (Mese 2)
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    python3-opencv \
    libopencv-dev \
    ros-humble-aruco \
    ros-humble-aruco-ros \
    ros-humble-aruco-msgs \
    # Controllo del Robot (ros2_control)
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    ros-humble-gz-ros2-control \
    # Simulazione Gazebo e Modelli Robot
    ros-humble-ros-gz \
    ros-humble-ros-gz-sim \
    ros-humble-ros-gz-bridge \
    ros-humble-xacro \
    ros-humble-robot-state-publisher \
    ros-humble-joint-state-publisher \
    ros-humble-joint-state-publisher-gui \
    # Gestione trasformate TF2 e Messaggi
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    ros-humble-geometry-msgs \
    # Strumenti di Build e Utility
    python3-colcon-common-extensions \
    python3-rosdep \
    sudo \
    git \
    nano \
    && rm -rf /var/lib/apt/lists/*

# Configurazione Utente non-root
ARG USER_ID
ARG GROUP_ID
RUN addgroup --gid $GROUP_ID user || true
RUN adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID user || true
RUN echo "user:user" | chpasswd
RUN echo "user ALL=(ALL:ALL) ALL" >> /etc/sudoers
USER user

# Creazione Workspace
RUN mkdir -p ${HOME}/ros2_ws/src
WORKDIR ${HOME}/ros2_ws/

# Setup di rosdep
RUN rosdep update

SHELL ["/bin/bash", "-c"]

# Sourcing automatico nel .bashrc
RUN echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >> ${HOME}/.bashrc
RUN echo "source ${HOME}/ros2_ws/install/setup.bash" >> ${HOME}/.bashrc
RUN echo "source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash" >> ${HOME}/.bashrc

USER root
RUN rm -rf /var/lib/apt/lists/*
USER user

WORKDIR ${HOME}/ros2_ws
