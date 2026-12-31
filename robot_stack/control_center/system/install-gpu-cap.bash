#!/bin/bash
# Install (or remove) the operator-console GPU cap helper. Run with sudo on Thor.
#   sudo bash install-gpu-cap.bash            install helper + sudoers rule for the dashboard user
#   sudo bash install-gpu-cap.bash uninstall  restore the clock (if capped) and remove both
# Nothing runs at boot: after any reboot the GPU uses the power mode's default clocks.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "sudo로 실행하세요."; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="${SUDO_USER:-yelee}"
HELPER=/usr/local/sbin/navigation-gpu-cap
RULE=/etc/sudoers.d/navigation-gpu-cap

if [ "${1:-}" = "uninstall" ]; then
  [ -x "$HELPER" ] && "$HELPER" off || true
  rm -f "$HELPER" "$RULE"
  echo "삭제 완료 (GPU 클럭은 전원 모드 기본값)"
  exit 0
fi

install -o root -g root -m 0755 "$HERE/navigation-gpu-cap" "$HELPER"
TMP="$(mktemp)"
echo "$USER_NAME ALL=(root) NOPASSWD: $HELPER" > "$TMP"
visudo -cf "$TMP" >/dev/null
install -o root -g root -m 0440 "$TMP" "$RULE"
rm -f "$TMP"
echo "설치 완료: $HELPER (sudoers: $USER_NAME, 이 도우미만 허용)"
sudo -u "$USER_NAME" sudo -n -l "$HELPER" >/dev/null && echo "확인: $USER_NAME 이(가) 비밀번호 없이 실행 가능"
