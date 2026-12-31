# SCOUT 사용자 웹

Thor의 8770 포트에서 접속 코드 없이 바로 열립니다. 요청과 작업 상태는 브라우저 세션별로 유지됩니다.

채팅과 음성의 받아쓰기는 같은 Claude Code 에이전트로 전달합니다. 공통 `brain/mac/CLAUDE.md`와 사용자 웹 규칙 `brain/mac/SCOUT_USER.md`를 함께 읽고 8765의 로봇 도구를 호출합니다. 제자리 수거는 관제와 같은 `sort_objects_here`로 처리합니다. `4층 수거` 버튼은 기존과 같이 `collect_patrol`을 직접 호출합니다. `작업 취소` 또는 “순찰 그만”은 일반 취소입니다. “그만하고 …”는 기존 작업의 정지를 확인한 후 새 요청을 처리합니다. “멈춰”나 “비상 정지”는 전체 정지를 보내며, 정지 잠금 해제는 운영 화면에서 합니다. 사용자의 대화 기록은 같은 브라우저 세션에서만 이어집니다.

웹 마이크를 쓸 때는 VS Code Remote SSH의 **Ports**에서 8770을 전달해 `http://localhost:8770/`으로 열거나, 신뢰된 인증서가 있는 사설 HTTPS 주소로 접속합니다. `http://127.0.0.1:8770/`에서는 채팅과 작업 버튼을 사용할 수 있습니다.

## 서비스 시작

`navigation`에서 아래 명령을 실행합니다. 음성 인식 모델은 첫 실행 시 다운로드됩니다.

```sh
/usr/bin/python3 -m venv brain/runs/scout-stt/venv
brain/runs/scout-stt/venv/bin/python -m pip install 'faster-whisper==1.2.1'
systemctl --user link "$PWD/brain/systemd/scout-user-stt.service"
systemctl --user enable --now "$PWD/brain/systemd/scout-user-web.service"
```
