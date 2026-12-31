# Source after creating the local Python 3.12 environment.
_capstone_mobile_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export CAPSTONE_MOBILE_ROOT="$_capstone_mobile_root"
export CAPSTONE_MOBILE_CONFIG="$_capstone_mobile_root/config/mobile.toml"
# ROS/Conda Python injections otherwise leak external packages into this venv.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
source "$_capstone_mobile_root/.venv/bin/activate"
unset _capstone_mobile_root
