#!/usr/bin/env bash
set -e
CAN_INTERFACE="${1:-can5}"
sudo ip link set "$CAN_INTERFACE" up type can bitrate 500000
ip -details link show "$CAN_INTERFACE"
