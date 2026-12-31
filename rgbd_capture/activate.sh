#!/usr/bin/env bash
# Source this file from any working directory.
_grasp_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "${_grasp_root}/.venv/bin/activate" ]]; then
    echo "Create the local environment first; see ${_grasp_root}/README.ko.md" >&2
    unset _grasp_root
    return 1
fi
source "${_grasp_root}/.venv/bin/activate"
unset _grasp_root
