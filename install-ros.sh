#!/bin/bash
# Package setup and the talker/listener check follow the ROS 2 Humble guide.
# https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst
set -euo pipefail

. /etc/os-release
if [[ ${ID:-} != ubuntu || ${VERSION_CODENAME:-} != jammy ]]; then
    printf 'This installer expects Ubuntu 22.04 (Jammy).\n' >&2
    exit 1
fi

export LC_ALL=C.UTF-8

printf 'Refreshing Ubuntu package lists and enabling Universe.\n'
sudo apt-get update --error-on=any
sudo apt-get install -y --no-remove software-properties-common ca-certificates curl python3
sudo add-apt-repository --yes --no-update universe

# An existing source that serves Humble packages can also supply the install.
humble_packages=$(apt-cache madison ros-humble-desktop)
if [[ -z $humble_packages ]]; then
    printf 'Installing the ROS 2 apt source for Jammy.\n'
    release_info=$(curl -fsSL --retry 3 \
        https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest)
    release=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])' \
        <<< "$release_info")
    if [[ ! $release =~ ^[0-9]+([.][0-9]+)+$ ]]; then
        printf 'Unexpected ros-apt-source release tag: %s\n' "$release" >&2
        exit 1
    fi

    ros_apt_deb=$(mktemp --suffix=.deb)
    trap 'rm -f -- "$ros_apt_deb"' EXIT
    asset="ros2-apt-source_${release}.jammy_all.deb"
    curl -fsSL --retry 3 -o "$ros_apt_deb" \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/$release/$asset"
    sudo dpkg --install "$ros_apt_deb"
fi

printf 'Installing Humble Desktop and the ROS development tools.\n'
sudo apt-get update --error-on=any
sudo apt-get install -y --no-remove ros-humble-desktop ros-dev-tools

if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
    sudo rosdep init
fi
rosdep update

cat <<'EOF'

Load ROS 2 Humble in each Bash terminal with:
    source /opt/ros/humble/setup.bash

For a quick check, run the talker and listener in separate terminals:
    ros2 run demo_nodes_cpp talker
    ros2 run demo_nodes_py listener
EOF
