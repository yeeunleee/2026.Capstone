# Thor RGB-D 탐지 설정

로봇 경로: `~/capstone_release/robot_stack/detection_skill`

## 구성

- yolo_ros **4.7.1**, commit `eb11e81f7dbd` (Python/Ultralytics), upstream 수정 없음.
- Thor aarch64, CUDA PyTorch `2.9.1+cu130`, torchvision `0.24.1`, Ultralytics `8.4.6`.
- `.venv`는 독립된 환경. Torch/CUDA binary는 기존 작동 환경에서 **파일을 독립 복사**했다.
  원본 팀 파일은 수정하지 않았고, 해당 팀 Python 코드 또는 가상환경을 런타임 경로에 연결하지 않는다.
  시스템 ROS/Python 패키지는 `--system-site-packages`로 사용한다.
- 시스템 CUDA PyTorch를 교체하지 않는다. upstream의 자동 `uv sync`는 빌드 PATH에서 uv를
  제외해 실행하지 않는다. 모든 노드는 명시적으로 탐지 `.venv/bin/python`으로 실행한다.
- CLIP vendor 원본은 수정하지 않고 전용 `.pth`로 등록했다. 모델 준비 때만 체크포인트를 읽고,
  실행용 `models/floor-world.pt`에는 텍스트 임베딩만 저장한다. 실행 중 CLIP 모델은 로드하지 않는다.
- 버전/패키지/모델 출처는 `runs/runtime-provenance.json`, `runs/pip-freeze.txt`,
  `models/manifest.json`에 기록한다. yolo_ros 4.7.1은 GPL-3.0, Ultralytics/CLIP fork의
  라이선스는 각 배포본을 그대로 보존한다.

## 실행과 중지

```bash
cd ~/capstone_release/robot_stack/detection_skill
bash service.bash start
bash service.bash status
bash run.bash pause
bash run.bash resume
bash run.bash probe 20
bash service.bash stop
```

`service.bash`는 systemd 사용자 transient service를 사용한다. 부팅 자동 시작을 등록하지 않는다.
전체 자식 프로세스를 함께 종료한다. 포그라운드는 `bash run.bash start` (Ctrl-C).
중복 실행은 flock으로 거부한다. 실행 로그는 `runs/service.log`.

## 입력/출력

입력은 기존 `/camera/camera/color/image_raw`와
`/camera/camera/aligned_depth_to_color/{image_raw,camera_info}`다.
카메라를 다시 열지 않는다. 현재 검증한 depth 단위는 `16UC1` millimetres다.

- 내부: `/perception/yolo/{detections,tracking,detections_3d}` (yolo_msgs).
- 외부: `/perception/objects_camera`, `/perception/objects` (vision_msgs/Detection3DArray).
- `/perception/objects`는 관측 시각 map TF가 있어야 발행한다. TF를 임의로 만들지 않는다.
- 설정 `config/detection.yaml`: small World 모델, FP16, 640 입력, 최대 5Hz, confidence 0.35,
  max_det 30. 실효 주기는 센서 전달·스케줄링에 따라 낮아질 수 있다.
- RGB/depth 입력은 25ms 내 동기화. 추적은 원본 영상 시각 일치, 3D는 최대 30ms 차이 허용.
  관측은 0.75초 이상 오래되면 표준 출력에서 폐기한다.
- 외부 센서 구독은 best-effort. 내부 RGB-D 전달은 reliable depth=1로 설정해 작은 큐를 유지한다.
- 현재는 일반 물체 위치 추정이며, 바닥 물체 검증/평면 제거/접근 자세 계산은 다음 단계다.
  파지를 위한 마스크 생성은 포함하지 않는다. grasping 팀은 자체 디텍팅을 사용한다.

## 클래스 변경

`config/detection.yaml`을 바꾸고 탐지 서비스를 정지한 뒤 다음을 실행한다.

```bash
PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" \
  .venv/bin/python prepare_model.py
bash service.bash start
```

모델과 설정의 클래스 목록이 다르면 실행을 실패시켜 잘못된 라벨로 추론하지 않는다.
upstream set_classes 서비스는 운영 변경 경로로 사용하지 않는다. 위 사전 저장 절차를 사용한다.

## 검증 한계

실제 흰색 선스틱(640×480 영상에서 약 26×20픽셀)을 테스트했다. 640 입력에서 bottle
confidence 약 0.055, 960 입력에서 약 0.138로 정상 기준을 통과하지 못했다. 선스틱/화장품
클래스를 추가해도 이 프레임에서 인식이 안정적이지 않았다. 낮은 threshold로 보이는 것만
성공으로 처리하지 않았다. 근접 재관측, 바닥 ROI/타일 추론, 실제 데이터 fine-tuning의 비교가 필요하다.

통합 설계와 다음 구현은 `../robot_integration/ARCHITECTURE.ko.md`를 참고한다.
