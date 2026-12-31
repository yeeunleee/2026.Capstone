# PiPER RGB-D 파지 사용법

공개 저장소의 장비 설정 및 모델 설치는 [루트 README](../README.md)를 먼저 참고하세요.

D435 촬영 → 바닥·작업대와 로봇 제외 → 물체 자동 분리 → GraspGenX 파지 후보 → cuRobo 경로 계획 → 실행 검사.
**물체 좌표·픽셀 영역·작업대 높이를 입력할 필요가 없다.** 여러 물체가 보이면 가까운 후보부터
파지를 계획하고, 경로를 만들 수 있는 첫 물체를 선택한다. 서로 떨어진 물체가 작업대에 놓인 장면을 대상으로 한다.

**현재 모델:** AgileX 공식 `piper_description_old.urdf`의 구형 관절 원점·축·제한을 사용한다.
공식 소스는 `assets/robots/piper_old/`에 커밋과 SHA256을 고정해 저장했다.
기존 로컬 링크 CAD·그리퍼·카메라·마운트 형상은 유지했다.
사용자가 제공한 floor-fit + gripper overlay 행렬은 그대로이며, 추가 관절 오프셋은 모두 0이다.
`pick-rgbd`, 실행 검사, `piper-arm` 관절 제한/park 충돌 검사, 복귀 계획 및 새 3D 뷰에 공통 적용한다.
SDK의 `move_j`에는 원래 엔코더 관절각을 보낸다. SDK의 신형 MDH FK 편의 함수는 구형 모드에서 사용하지 않는다.
실행 전에는 공식 구형 체인과 실제 계획 URDF의 FK 및 선택 프로필 일치를 검사한다.
구형 공식 파일의 J1 상한은 2.168 rad(약 124.2°)이며 그대로 적용했다.

```bash
curobo-grasp model-profile             # 현재 선택 확인
curobo-grasp model-profile mdh         # 이전 MDH 기본 설정으로 복귀
curobo-grasp model-profile urdf-old    # 구형 URDF로 전환
```

이 선택은 `config/robot_profiles.json`에 저장된다. 이미 실행 중인 복귀 웹 서버는 재시작해야 새 선택을 읽는다.
기존 MDH 파일은 삭제/수정하지 않았다. 코드까지 포함한 원본 백업과 해시 목록은
`backups/mdh_before_urdf_old_20261125T171103+0900/`에 있다.
열린 그리퍼 메시와 관측 점군의 충돌 검사를 자동 실행하며, 물체를 든 상태의 충돌 검증은 `--move --stop-after lift`에서 별도로 요구한다.
2026-11-23 이전 실기 기록은 [PHYSICAL_TEST.ko.md](PHYSICAL_TEST.ko.md)에 있다.

## 1. 터미널 시작

이 장비의 Thor/aarch64·Python 3.12·CUDA 13 환경 기준이다. 설치된 환경에서는 다음만 실행한다.

```bash
cd ~/capstone_release/grasp_pipeline
source activate.sh
curobo-grasp doctor --gpu
```

`cuda_available: true`인지 확인한다. `doctor`는 현재 선택한 프로필의 물리 모델을 검사한다.
최초 설치만 `bash tools/bootstrap.sh`, `source activate.sh`, `curobo-grasp fetch-assets` 순서로 실행한다.

SAM3 클릭 선택은 `.venv-sam3` 전용 프로세스에서 실행한다. 기존 `.venv`의 Torch/CUDA를 읽기 전용으로
재사용하고 torchvision·SAM3 의존성은 별도 환경에 설치하므로, cuRobo 환경을 업그레이드하지 않는다.
SAM3 소스 커밋과 추가 패키지 버전은 `scripts/setup_sam3.py`, `config/sam3-constraints.txt`에 고정했다.

```bash
# 이 장비에는 설치와 GPU 검증을 완료했다. 재확인:
python scripts/setup_sam3.py --check
# 새 환경 설치 시, 사용 가능한 공식 SAM3 체크포인트를 지정:
python scripts/setup_sam3.py --checkpoint /path/to/sam3.pt
```

선택 화면을 닫으면 SAM3 프로세스를 종료한 뒤 GraspGenX/cuRobo를 실행한다.
환경·GPU·가중치 SHA-256은 `assets/sam3-environment.json`에 기록한다.

### RealSense + SAM3 실시간 웹 실험

```bash
cd ~/capstone_release/grasp_pipeline
bash scripts/sam3_live.sh
```

스크립트는 같은 터미널에서 `sudo -v`로 인증한 뒤 일반 사용자로 `sam3-live`를 실행한다.
**카메라·SAM3 시작 전에 GPU 최대 클럭 상한을 실행 직전 상한의 50%로 제한한다.**
현재 장비의 1,386 MHz 상한에서는 693 MHz를 사용한다. 순간 GPU 사용률이나 메모리를 절반으로 제한하는 옵션은 아니다.
상한 쓰기와 읽기 검증에 실패하면 카메라·SAM3를 시작하지 않는다. 관리자 권한은 클럭 파일 쓰기에만 사용한다.
기존 `pick-rgbd`와 같은 잠금을 사용하므로 두 프로그램을 동시에 실행할 수 없다.

터미널에 출력된 `http://127.0.0.1:8097/?token=...` 주소를 연다. VS Code Remote SSH에서는
Ports에 `8097`을 전달하고, 실제 전달된 로컬 포트로 접속한다. URL의 `token`도 포함해야 한다.
토큰 파일을 재사용하므로 위 스크립트로 재시작해도 북마크 주소가 유지된다.

- 왼쪽은 실시간 RGB와 native depth, 오른쪽은 **추론에 사용한 RGB 위의 SAM3 마스크**다.
- 프롬프트를 입력하고 추론한다. **프레임 고정** 후 프롬프트를 바꾸면 같은 장면을 비교할 수 있다.
- 표시 threshold는 재추론 없이 적용한다. 마스크 번호·점수·픽셀 수와 통과 여부를 목록에서 확인한다.
- 후보 최소 점수(기본 0.01) 이하는 수집하지 않는다. 더 낮은 점수를 실험하려면 후보 최소 점수를 낮춰 재추론한다.
- 연속 추론, 마스크별 표시, 기준 미달 후보 표시, 불투명도 조절, ZIP 저장을 지원한다.

종료는 실행 터미널에서 Ctrl+C다. SAM3 종료를 확인한 뒤 기존 GPU 상한·하한을 복원하며,
설정과 적용 결과는 실행 폴더의 `gpu-clock.json`에 남는다. 종료 확인에 실패하면 낮은 상한을 유지한다.
전원 차단·SIGKILL에서는 복원 코드를 실행할 수 없다.

직접 실행할 때도 50%가 기본이다. 비율을 바꾸려면 `(0, 1]` 범위로 지정한다.

```bash
source activate.sh
sudo -v
curobo-grasp sam3-live --gpu-clock-ratio 0.5
```

현재 설치한 사용자 서비스는 `systemctl --user start/stop capstone-sam3-live`로 제어한다.
서비스에도 `--gpu-clock-ratio 0.5`를 명시했으며, 클럭 쓰기 권한이 없으면 추론 전에 종료한다.
터미널의 sudo 인증은 백그라운드 서비스에 공유되지 않을 수 있으므로, 권한 오류가 나면 위 스크립트로 실행한다.

## 2. 팔과 카메라 준비

Scout를 정지하고, 다른 카메라 뷰어·키보드 조작 프로그램을 종료한다. 각 장치는 한 프로그램만 점유할 수 있다.
기존 hand-eye 뷰어 서비스가 실행 중이면 `systemctl --user stop capstone-handeye-viewer`로 종료한다.
아래 프로필은 교체한 팔과 D435용이다. 팔 토크가 꺼져 있으면 무게를 받친 뒤 `hold`를 실행한다.

```bash
source ../piper_realsense/activate.sh
piper-can-up
piper-arm status
piper-arm hold
piper-keyboard
```

키보드에서 `e`는 활성화, `1`~`6`과 `+`/`-`는 관절 조절, `o`는 그리퍼 1 mm 열기다.
물체가 보이는 자세를 잡고 그리퍼를 약 80 mm로 연 뒤 `q`로 종료한다. 자세 유지 토크는 남는다.
시작 관절각은 제한에서 0.03 rad(약 1.7°) 이상 떨어져 있어야 한다. 촬영부터 실행까지 팔·물체를 정지시킨다.
`pick-rgbd`는 촬영 요청마다 수동 관절 피드백을 50Hz로 모아 새 0.5초 정지 관측 창을 확보한다.
최초 카메라 예열과 겹쳐 수행하며, 최근 0.5초 동안 각 관절의 현재값 대비 변화가 0.003rad 이하여야 한다.
정지 확인 실패는 SAM3·후보 생성·경로 계획 전에 중단하고, `capture/raw/native.npz`와
`worker_status.json`의 `stationary_feedback`에 관측 시간·샘플 수·관절 변화량을 기록한다.

다시 파지 환경으로 돌아와 모델을 갱신한다. 설치 후 처음이나 보정·물리 설정 변경 후 실행한다.

```bash
source activate.sh
curobo-grasp build-physical \
  --setup calibration/physical_setup_floorfit_urdf_old_20261125.json \
  --handeye-file calibration/handeye_floorfit_urdf_old_20261125.json \
  --out models/physical_urdf_old_20261125
```

## 3. RGB-D에서 한 명령으로 파지

### 카메라 연결 재사용과 비동기 리뷰 생성

`pick-rgbd`는 GPU 모델 상주 옵션과 독립적으로 촬영 전용 프로세스를 사용한다.
`--all` 한 번의 실행 동안 카메라 연결을 유지하고 최초에만 예열한다. 각 회차에는 정지 확인 이후에
새로 수신한 RGB-D 한 장과 해당 시점의 관절 피드백을 저장한다. 이전 요청의 프레임·반복 센서 프레임 번호·
오래된 프레임·피드백 시각 불일치를 거부한다. CAN은 촬영 요청 동안만 점유하고, 응답 전에 반환한다.
기존 5프레임 반복 저장과 별도 스냅샷 변환 프로세스를 생략하며 원본과 스냅샷 파일 형식은 유지한다.
`--closing-noise-tolerant`로 관측 이력을 요청한 경우에는 기존 이력 수집 경로를 사용한다.

깊이 미리보기·장면·궤적 PNG는 회차별 입력 파일로 작업을 예약하고 실행 검사 후 별도 CPU 프로세스에서
생성한다. 원본 촬영·좌표·계획·충돌 검사 결과는 기존처럼 먼저 확정하며 SAM3 선택/분할 화면용 자료도
즉시 생성한다. 리뷰 프로세스는 하나만 사용하고 CPU 우선순위와 수치 라이브러리 스레드 수를 낮춘다.
`--no-move`도 이 경로를 사용하며 정상 명령 종료 때 남은 리뷰 작업을 기다린다. 오류·Ctrl+C에서는
카메라를 정리하고 남은 리뷰 작업을 취소한다. 리뷰 생성 오류는 실행 결과와 분리해 기록한다.
직접 사용하는 `capture` 명령과 저장 영상용 `pipeline` 명령의 기존 동작은 유지한다.

회차의 `capture/raw/worker_status.json`에 카메라 재사용·CAN 반환·프레임 수와 촬영/변환 시간이 남는다.
명령 루트의 `camera-session.json`에는 카메라 종료 결과, `postprocess.json`에는 리뷰 완료/실패/취소 수,
`postprocess/*.result.json`에는 리뷰별 대기·처리 시간이 남는다. `pick.json`의 `capture`, `pipeline`,
`before_motion`과 함께 비교한다. 카메라 최초 시작이 포함되는 첫 회차와 이후 회차를 구분해야 한다.
이 변경은 모의 장치·CPU 테스트와 저장 장면 변환 비교로 검증했으며 실제 촬영의 단축 폭은 아직 측정하지 않았다.

### 모델을 상주시켜 반복 로딩 줄이기

운영 관제를 시작하면 SAM3·GraspGenX·cuRobo를 백그라운드에서 미리 준비한다.
준비 중에 분류·수거를 요청하면 모델 준비가 끝날 때까지 기다린다.
독립 실행하는 `pick-rgbd`도 `config/runtime.toml`의 `enabled = true` 설정을 따라 같은 워커를 사용한다.
초기 상주 모드 검증에서 Thor 셧다운이 발생한 이력이 있으며, 모델 준비와 실행에는 아래 693 MHz 상한을 적용한다.

상주 모드의 GraspGenX는 기존 PiPER 형상·후보 200개·native 강제
조건을 그대로 사용하고, SAM3는 별도 `.venv-sam3` 워커를 유지한다. cuRobo 서비스는 지도 생성과
플래너를 재사용한다. 촬영·선택 화면·로봇 실행은 호스트 CLI가 담당한다.

```bash
cd ~/capstone_release/grasp_pipeline
source .venv/bin/activate
sudo -v
curobo-grasp runtime-service start       # 모델 로딩 + 합성 입력 워밍업, 카메라/로봇 접근 없음
curobo-grasp runtime-service status
curobo-grasp pick-rgbd --no-move           # 계획만 확인
curobo-grasp pick-rgbd                    # 파지 실행
curobo-grasp runtime-service stop       # GPU 작업을 마친 뒤 모델 메모리 해제
```

서비스를 미리 시작하지 않으면 `pick-rgbd`가 **촬영 전에** 필요한 모델을 준비한다. 반복 호출과 `--all`은
같은 워커를 사용한다. `--no-runtime`으로 기존 일회성 SAM3·GraspGenX·지도 생성 경로를 사용할 수 있다.
기존 cuRobo 플래너 서비스는 이 경로에서도 재사용한다.

`config/runtime.toml`의 `idle_timeout_s = 0`은 자동 종료를 끈다. 작업 후 `runtime-service stop`으로
명시적으로 종료한다. 모델/소스/그리퍼/native 설정이 달라지면 호환되지 않는 워커나 모델을 다시 준비한다.
속도 설정은 기존 플래너 버전 검사로 반영한다. 지도는 매 요청마다 reset 후 새 촬영과 대상 제외 마스크로
다시 만든다. SAM3도 이미지별 세션을 종료할 때 임베딩을 해제하고 모델 가중치는 유지한다.

GPU 클럭 제한은 기존 정책을 적용한다. 추가로 상주 워커는 실제 최대 상한이
`max_gpu_clock_hz = 693000000` 이하인지 확인하며, 초과하면 모델 로딩·추론·지도 생성·계획을 거부한다.
이는 현재 Thor의 1,386 MHz 상한을 50%로 제한한 값이다. 클럭 제한 확인 없이 GPU 검증을 실행하지 않는다.
이미 693 MHz 이하로 제한된 상태에서는 상주 모드가 그 상한을 유지하며 반복해서 반으로 낮추지 않는다.

실행 결과의 `pick.json`에는 `timings_s.before_motion`(pick 시작부터 실행 검사 완료까지), `capture`,
`runtime_ready`, `pipeline` 시간이 기록된다. `before_motion`은 실제 로봇 이동 시간을 포함하지 않는다.
첫 호출은 모델 준비 시간이 포함되므로 미리 워밍업한 뒤 반복 호출 시간을 비교한다.
`pipeline/pipeline.json`의 `runtime`, `planning_service.reused`와 `sam3-runtime.json`의 `reused`/`loads`로
재로딩 여부를 확인할 수 있다. 상주하는 동안 GPU/공유 메모리를 계속 사용한다.

저장된 RGB-D로만 비교하려면 다음을 사용한다. 카메라·로봇을 열지 않고, GPU 클럭 제한을 검증한 뒤
일회성 경로 1회와 상주 경로 2회, SAM3 클릭 추론을 실행한다. 이 측정에는 촬영과 실제 이동이 포함되지 않는다.

```bash
python tools/benchmark_runtime.py runs/20261202T073219.603847Z/cycles/000
```

2026-12-02 Thor 693 MHz에서 같은 저장 장면의 일회성 처리는 35.10초, 준비된 상주 처리는 11.73초와
11.98초였다. 비교 양쪽 모두 cuRobo 플래너는 이미 준비된 상태다. 최초 전체 워밍업은 별도 약 70~76초였으며,
장면·파지 후보·CPU 부하에 따라 반복 처리 시간이 달라진다. 기록은
`runs/resident-runtime-validation-20261202T082646Z/benchmark.json`에 저장했다.

### 같은 상주 서비스를 Docker에서 실행

현재 장비의 Ubuntu 24.04·Python 3.12·CUDA 13 환경에 맞춘 `compose.yaml`과 Dockerfile을 제공한다.
기존 고정 버전 `.venv`/`.venv-sam3`, 모델·native 엔진·캐시와 절대 경로를 그대로 마운트하고,
호스트 TensorRT 10 ABI 라이브러리를 읽기 전용으로 연결한다. 새 장비에는 먼저 동일한 환경을 준비해야 한다.
기반 이미지는 NVIDIA Thor 안내의 CUDA 13 이미지다:
<https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_cuda.html>

```bash
sudo -v
bash tools/runtime_containers.sh config  # 적용할 Compose 설정 확인
bash tools/runtime_containers.sh up      # 이미지 빌드, 3개 워커 시작, 클럭 제한 적용 후 워밍업
CAPSTONE_RUNTIME_EXTERNAL=1 curobo-grasp pick-rgbd --runtime --no-move
CAPSTONE_RUNTIME_EXTERNAL=1 curobo-grasp pick-rgbd --runtime
bash tools/runtime_containers.sh down
```

컨테이너는 Unix 소켓으로만 통신하고 카메라·CAN 장치를 연결하지 않는다. 클럭 변경은 호스트 CLI에서
수행하고 컨테이너는 상한 파일을 읽기만 한다. `CAPSTONE_RUNTIME_EXTERNAL=1`은 컨테이너가 없거나
소스가 바뀐 경우 호스트 워커를 별도로 띄우는 대신 명확히 실패하도록 한다. 이미지/컨테이너를 갱신한 뒤
다시 `up`으로 워밍업한다. Docker 소켓 권한 또는 터미널의 sudo 인증이 필요하다.

`pick-rgbd`는 GPU 초기화 전에 **현재 GPU 최대 클럭의 50%**를 상한으로 적용한다.
현재 상한 1,386 MHz에서는 지원 주파수인 693 MHz를 사용한다. CPU·메모리 클럭과 전력 모드는 변경하지 않는다.
클럭 쓰기에 관리자 권한이 필요하면 먼저 터미널에서 `sudo -v`로 인증한다. 프로그램은 클럭 파일 쓰기만
`sudo -n`으로 수행하며, 권한 부족이나 적용값 검증 실패 시 촬영·GPU 작업 전에 중단한다.
이 상한은 실행 중 다른 GPU 프로그램에도 적용된다. 종료 시 GPU 작업이 끝난 것을 확인하고 기존 클럭을 복원한다.
예외·Ctrl+C·SIGTERM도 정리하며, 중단 시 진행 중인 재사용 플래너를 종료하고 CUDA 정리를 기다린다.
종료 확인이나 복원에 실패하면 낮은 상한을 유지할 수 있으며 실행 폴더의 `gpu-clock.json`에 원인을 기록한다.
SIGKILL·전원 차단에서는 프로그램의 복원 코드가 실행되지 않는다.

`--gpu-clock-ratio 0.75`로 비율을 바꿀 수 있고, `--gpu-clock-ratio 1`은 현재 상한을 유지한다.
비율은 `(0, 1]` 범위이며, 목표 이하의 지원 주파수를 고른다. 기준은 순간 클럭이 아닌 실행 직전의 **최대 상한**이다.

```bash
# 새 RGB-D 촬영 → 화면에서 물체 선택 → native 추론 → 집기 실행
curobo-grasp pick-rgbd

# 촬영·화면 선택·계획까지만 수행 (구동 없음)
curobo-grasp pick-rgbd --no-move

# 화면 클릭 대신 자동 물체 선택으로 집기 실행
curobo-grasp pick-rgbd --no-select

# 일반 추론으로 계획만 확인
curobo-grasp pick-rgbd --no-fast --no-move
```

CLI 기본값은 `--move --select --max-age 120 --fast`다. 이 네 옵션은 생략할 수 있으며,
기존처럼 명시해도 동작한다. 실제 집기 실행은 기존 관절·보정·충돌·피드백 검사를 통과한 경우에 진행한다.
기본 SAM3 선택 모드(`--select`)는 촬영 후 선택 화면을 연다. RGB에서 잡을 물체를 클릭하면 SAM3가 마스크를 만든다.
주황색 영역을 확인하고 **이 물체로 계획**을 누른다. 다시 클릭하면 마스크를 새로 만든다.
깊이 군집은 선택 범위를 제한하지 않는다. RGB 마스크는 촬영 파일의 depth-to-color 보정과
가림 관계로 native-depth 마스크에 연결한다. 물체 점군에는 TSDF를 사용하지 않는다.
RGB 마스크를 5×5 커널로 깎은 뒤 대응 depth에서 0 이하·4 m 초과와 기준 깊이(20백분위)의
앞 10 cm·뒤 25 cm 밖인 값을 제거한다. 유효 depth가 80개 미만이면 선택을 거절한다.
XYZ로 변환한 점을 카메라 좌표의 2.5 mm 격자로 솎고 최대 4,096개를 사용한다.
이 점군을 한 번 생성해 GraspGenX, 그리퍼의 대상 볼록 껍질, 대상 주변 15 mm 거리 계산에 함께 전달한다.
실패해도 다른 물체로 넘어가지 않는다. RGB에 물체가 보여도 Depth가 없으면 선택할 수 없다.
선택 화면 주소는 터미널과 `pipeline/selection-viewer.json`에 기록한다.

GraspGenX는 확산 후보 **200개**를 한 번 생성한다. 기본 점수 임계값은 없고 전부 보존한다.
`--threshold`를 명시한 경우만 해당 점수로 제한하며, `-1`은 제한 없음이다.
파지 목표의 열린 그리퍼 메시 필터를 통과한 후보 중 **시선각 60° 미만 우선, 각 그룹 내 점수 내림차순**으로
최대 **40개**를 cuRobo에 순서대로 넣고 첫 성공에서 중단한다. 시선각은 카메라→물체 중심과
그리퍼 손바닥→손끝 방향 사이 각도다. `approach`만 요청하면 미래 파지 목표의 사전 충돌 필터를 생략한다.
40개가 모두 실패해도 자동으로 새 후보를 생성하지 않는다. 최종 실행 조건은 실제 계획 궤적 검사다.

원본 관측 지도는 보존한다. 경로 계획에는 선택한 물체의 관측 3D 점군과 최단거리 **15 mm 이내**인
관측점을 제외한 Depth로 새로 만든 ESDF를 전달한다. 픽셀 수나 물체 사각형을 늘리는 방식이 아니다.
자동 선택 모드에서 다음 물체를 시도할 때도 원본 관측에서 다시 생성하므로 이전 제외가 누적되지 않는다.
고정 바닥 상자·자기 충돌과 cuRobo의 전체 링크 검사는 유지한다.
별도의 그리퍼 메시 검사에도 대상 주변 15 mm 관측점 제외를 적용한다.
ESDF의 현재 20 mm 격자는 제외 반경과 별개이며, 경계는 격자 근사다.
뷰어의 `대상 제외 후 경로 장면`, `경로 지도에서 제외한 점`으로 원본과 비교할 수 있다.
촬영 유효시간은 SAM3 준비·선택 대기 중에도 계속 경과한다.
`--box`를 지정하면 기본 클릭 선택을 건너뛴다. `--select`와 `--box`를 명시적으로 함께 쓸 수는 없다.

출력 첫 줄에 결과 폴더가 표시된다. `--out`을 생략하면 매번 새 `runs/` 폴더를 만든다.
로컬 브라우저에 3D 진단 뷰어가 자동으로 열린다. 터미널에서 실제 주소를 확인하거나 실행 폴더의
`viewer.json`을 확인한다. 뷰어는 별도 프로세스로 동작해 명령이 실패하거나 종료돼도 남는다.
브라우저에서 물체·후보를 선택하면 목표 TCP, 점수, IK 위치·회전 오차, 반환 관절각과 관절 제한을 볼 수 있다.
`검사에 사용한 충돌 구`로 충돌 모델을 표시하고, 성공한 계획은 `계획 재생` 탭에서 확인한다.
`후보 필터`로 계획 후보·원본 전체·점수 미달·40개 계획 상한 제외·그리퍼 충돌·IK 실패·경로 실패를 구분한다.
목록에 원본 후보 ID, 시선각, 계획 우선순위를 함께 표시한다.
충돌 구 형상 재검사는 원래 solver의 제약 판정과 별도로 표시하며, 기록되지 않은 제약 원인을 추정해 확정하지 않는다.
그리퍼 추가 검사는 성공 코드의 열린 메시·관측 점군 기준을 우리 코드에 구현했다.
우리 물리 모델의 **80 mm 열린 그리퍼 CAD** 표면에서 2,000점을 샘플링한다.
관측 장면은 depth 2픽셀 간격·4 mm 복셀로 줄이고, 대상과 15 mm 이내인 점을 제거한다.
고정된 2~12 cm 위치 검사는 하지 않는다. 생성된 계획의 실제 관절 궤적을 FK로 변환해 검사한다.
`approach`만 요청하면 그 궤적만 검사하고, 미래의 파지 위치를 검사하지 않는다.
접근 궤적은 20개 자세에서 전체 장면과 **20 mm**, 파지 궤적은 모든 저장 자세에서 대상 주변 30 cm 장면과 **5 mm** 여유를 요구한다.
동일한 물체 점군으로 만든 볼록 껍질 안으로 그리퍼 표면이 **2 mm 초과** 침투해도 탈락한다.
이 검사는 80→0 mm 닫힘 이동을 예측하는 검사가 아니다. 기존 10 mm 닫힘 스윕은 새 파이프라인에서 호출하지 않는다.
통과한 경우에만 `gripper_collision_checked=true`를 기록하고 `closing_sweep_collision_checked=false`는 유지한다.
실패한 자세는 건너뛰고 같은 물체의 다음 후보를 시도한다. 팔 경로만 가능한 경우 미리보기는 남겨도 실행을 차단한다.
뷰어의 `그리퍼 충돌` 상태와 상세 실패 원인으로 확인할 수 있다. 물체를 든 상태의 충돌 검사는 별도로 남아 있다.
촬영 전에 `piper-arm park --move`로 복귀하면 그리퍼에 80 mm 개방도 명령한다.
파지 실행 시 실측 개방폭은 계획 폭(기본 80 mm) 대비 ±20 mm까지 허용한다. `pick-rgbd`가 자동으로 그리퍼를 열지는 않는다.
촬영 유효시간·현재 자세 등 기존 실행 조건도 통과해야 한다.

실행은 저장된 궤적의 시간표에 맞춰 관절 목표를 연속 전송한다. 원래 waypoint를 모두 유지하며,
목표 100 Hz에 맞춰 각 구간을 세분화한다. 매 점마다 정지하지 않고 구간 끝에서만 도착을 확인한다.
통신·활성화 상태와 0.025 rad 경로 추종 오차를 매 명령에서 확인하며, 명령 지연이 50 ms를 넘으면 중단 후 현재 자세를 유지한다.
이 추종 오차는 다음에 보낼 목표 관절각과 현재 엔코더 관절각의 차이 중 6축 최대값이며,
0.025 rad는 약 1.43°다. 물체 위치나 TCP 위치의 거리 오차가 아니며 정상적인 모터 추종 지연도 포함될 수 있다.
오차 초과 시 `execution.json`의 해당 이벤트 `tracking_failure`에 관절 이름, 목표·실측·직전 전송 각도와
부호 있는 관절별 오차를 남긴다. 이 값으로 속도 지연인지 다른 편차인지 추가로 확인한다.
`pick-rgbd`의 기본값은 `config/motion.toml`의 **`pick_speed_scale = 4.0`**이다.
이전 기본 배율 2.0 대비 접근·파지 하강·후퇴의 시간 간격을 1/2로 줄이는 것을 목표로 하고,
관절 속도 상한은 **0.8 rad/s**, 컨트롤러 설정은 **40%**로 적용한다.
연결된 투하·park 복귀에도 배율 4.0을 전달해 경로 이동 시간을 줄인다.
그리퍼 안정 확인·도착 확인 등은 기존 기준을 사용한다.
직접 실행하는 `piper-arm park`, `drop`, `piper-keyboard`의 공통 기본값은 `speed_scale = 2.0`이다.
`--speed-scale 2`로 이전 pick 속도를 선택할 수 있다. `runtime-service start`도 pick 기본 배율로 워밍업한다.
촬영 시 이미 조회한 6축 펌웨어 속도·가속도 제한을 프레임에 저장해 계획 단계에서 사용한다.
각 구간의 수치 미분과 계획에 기록된 속도·가속도 모두를 확인하고, 펌웨어 제한의 95% 이내가 되도록
필요한 구간의 시간만 늘린다. 설정된 속도 상한과 200 Hz 전송 한계도 함께 적용한다.
실행 직전에도 실제 연결에서 읽은 제한으로 시간을 다시 맞추고 기존 펌웨어 검사를 통과한 뒤 이동한다.
이전 촬영 데이터에 제한 기록이 없어도 실행 직전 보정은 적용된다. 잘못되거나 누락된 실측 제한은 실행을 차단한다.
`plan.json`의 `firmware_timing`·`phase_speedup`에 계획 시 보정 결과를 남기고,
`execution.json`에는 실제 읽은 `firmware_limits`와 최종 보정 결과를 남긴다.
실행에 사용한 시간표는 별도 `execution-plan.json`에 저장한다. 병렬 선계획도 최신 촬영의 제한으로 다시 보정한다.
가속도 한계가 있는 구간은 목표인 2배 속도보다 느릴 수 있다.
전체 사이클 시간에는 확인·촬영·그리퍼 대기가 포함되어 정확히 절반이 되지는 않는다. 경로와 waypoint는 유지한다.
설정이나 배율을 바꾼 뒤에는 새로 계획한다. 계획·실행 설정이 다르면 실행을 차단한다.

```bash
curobo-grasp pick-rgbd                        # pick 기본 배율 4: 이전 대비 이동 속도 2배 목표
curobo-grasp pick-rgbd --speed-scale 2        # 이전 pick 속도
curobo-grasp pick-rgbd --speed-scale 1        # 최초 속도
piper-arm park --move                         # 공통 기본 배율 2
piper-arm drop left --move                    # 공통 기본 배율 2
piper-keyboard                               # 공통 기본 배율 2
```

왼쪽 투하 자세를 `piper-arm save-drop left`로 기록하고 단독 투하를 확인했다면 다음 명령으로
집기부터 바구니 투하까지 연결한다. `--drop-bin`을 생략하면 기존처럼 집기까지만 수행한다.

```bash
curobo-grasp pick-rgbd --drop-bin left
# 이동 없이 촬영·파지 계획과 저장된 투하 목표 확인
curobo-grasp pick-rgbd --no-move --drop-bin left
```

순서는 파지 → 그리퍼를 닫은 채 기존 `grasp` 경로를 역순으로 후퇴 → 기록한 바구니 위 관절 자세로
직접 이동 → 도착·정지 확인 → 그리퍼 80 mm 개방 → 0.5초 대기 → 해당 자세 유지다.
새 IK와 자동 `lift` 계획은 추가하지 않는다. 요청에 따라 후퇴·투하에 물체 크기 제한과 들고 있는
물체의 충돌 검사를 추가하지 않으며, 기존 파지 검사와 관절·피드백·도착 검사는 유지한다.
`--drop-bin`은 기본 `--stop-after grasp`와 함께 사용한다. `approach`·`lift`와의 조합은 거부한다.
그리퍼 간격으로 파지에 실패한 경우, 후퇴·이동에 실패한 경우에는 다음 단계로 진행하지 않고
현재 자세 유지를 시도한다. 투하 목표 도착 전에는 그리퍼를 열지 않는다.
투하·복귀 목표 도착은 기존 0.003 rad 기준으로 확인하고, 이후 그리퍼 개방 중·개방 후의
자세 유지에는 관절별 0.018 rad(약 1.03°) 편차를 허용한다. 이탈 오류에는 관절 번호와 편차를 표시한다.
물체를 운반하는 동안 기존 그리퍼 닫기 명령을 유지하며, 물체가 눌리거나 자리를 잡으면서 생기는
실측 폭 변화는 허용한다. 빈 그리퍼 복귀용 폭 변화 2 mm 검사는 투하 이동에 적용하지 않으며,
그리퍼 통신·오류·토크와 관절 도착 검사는 계속 적용한다.

기본 자세 파일은 `piper_realsense/config/drop_left.json` 또는 `drop_right.json`이다.
다른 파일을 사용하려면 `--drop-pose-file /절대/경로/drop_left.json`을 추가한다.
파일 존재·형식·CAN 어댑터·기록된 관절 제한은 촬영 전에 확인하고, 실제 컨트롤러·펌웨어 일치는
모터 구동 전에 다시 확인한다. 오른쪽은 오른쪽 파일을 기록한 뒤 `--drop-bin right`로 사용할 수 있다.
전체 동작은 하나의 CAN 잠금·연결에서 이어지며, `--speed-scale`도 같은 배율로 적용한다.

실행 폴더의 `drop-target.json`에 이번에 사용할 자세를 복사해 고정한다. 실행 중 원본 자세 파일을
갱신해도 이번 투하 목표는 바뀌지 않는다. `execution-check.json`에는 후속 단계와 관절 목표를,
`execution.json`에는 `retreat`·`drop` 이벤트 및 투하 결과를, `pick.json`에는 전체 완료 결과를 기록한다.

### 클릭 없이 모든 물체를 가까운 순서로 집기

서로 많이 겹치지 않는 물체를 대상으로 SAM3에 `object` 텍스트를 전달한다. 물체별 RGB 마스크를
기존 native-depth 대응·점군 정제에 연결하고, **로봇 베이스 원점에서 관측 물체 중심까지의 3D 거리**로
정렬한다. 가장 가까운 물체부터 기존 GraspGenX·cuRobo 검사를 시도하고, 계획이 불가능하면 다음 물체를 시도한다.
`object`는 일반 텍스트 개념이므로 모든 물체의 검출을 보장하지 않는다. 먼저 `objects.png`로 분할과 순서를 확인한다.
일반 `object`의 점수는 0.5보다 낮을 수 있어 텍스트 검출 기본 기준은 **0.3**이다.
전체 물체 폭이 그리퍼 개방폭보다 크다는 이유만으로 제외하지 않으며, 실제 잡을 부분과 그리퍼 자세의
가능 여부는 GraspGenX·그리퍼 충돌·경로 검사에서 판단한다.

```bash
# 촬영·텍스트 분할·가장 가까운 실행 가능 물체의 계획만 확인
curobo-grasp pick-rgbd --prompt object --all --drop-bin left --no-move

# 모든 대상: 촬영 → 가까운 물체 파지 → 후퇴 → 왼쪽 바구니 투하 → park 복귀 → 새 촬영
curobo-grasp pick-rgbd --prompt object --all --drop-bin left

# --all은 --prompt object를 기본으로 사용
curobo-grasp pick-rgbd --all --drop-bin left

# 텍스트로 선택한 물체 하나만 집기
curobo-grasp pick-rgbd --prompt object
```

연속 집기는 저장된 `drop_left.json`/`drop_right.json`과 `park_pose.json`을 사용한다. `park`는
다음 장면이 보이는 촬영 자세여야 한다. 첫 촬영은 현재 자세에서 수행하고, 첫 투하 이후부터 저장한 `park`로 복귀한다.
다른 복귀 자세 파일은 `--park-pose-file /절대/경로/park_pose.json`으로 지정한다.
투하·복귀 목표는 실행 시작 시 복사해 고정하며, 물체 한 개의 파지·후퇴·투하·복귀는 같은 CAN 연결에서 이어진다.
복귀에는 기존 park의 CAD 경로 검사·관절 제한·피드백·도착·그리퍼 개방 검사를 적용한다.
자동 복귀 전에 토크가 켜진 관절 피드백이 0.2초 동안 0.001 rad 이내로 정지했는지 확인한다.
CAD 검사 전후의 관절 변화가 기존 시작 허용치 0.002 rad를 넘으면 새 정지 자세에서 경로를 다시 만들고
CAD·개방 검사를 모두 재수행한다. 검사는 총 3회로 제한하고, 계속 변하거나 토크·그리퍼 상태가 바뀌면 중단한다.
`execution.json`의 `return` 이벤트 `start_checks`에 검사별 관절값·차이·허용치·결과를 남긴다.
현재 투하 단계의 들고 있는 물체 충돌 검사 범위는 앞서 설명한 기존 정책과 같다.

매 물체를 처리한 뒤 새 RGB-D와 충돌 지도를 만든다. 기본 `--lookahead`는 초기 SAM3가 분리한 물체를 거리순으로
유지하고, 현재 물체를 집기·후퇴·투하·복귀하는 동안 다음 물체 하나의 GraspGenX 후보와 cuRobo 경로를 별도
프로세스에서 계산한다. 다음 경로의 시작점은 저장된 park 관절각과 현재 모델 오프셋을 적용한 값이다.
계산 프로세스는 카메라·CAN에 접근하지 않으며, 같은 플래너의 지도 갱신·계산·검증 요청은 직렬화한다.

복귀 후 새 촬영에서 시작 관절각(0.003 rad), 초기 대상 표면의 대응, 현재 장애물 지도를 확인한다.
대상 대응은 원래 표면의 95% 이상이 4 mm 이내에서 다시 관측되고 대응점 변위가 3 mm 이하여야 한다.
저장 경로 전체를 0.005 rad 이하 간격으로 보간해 현재 cuRobo 장면·자가 충돌·관절 범위를 검사하고,
그리퍼는 원래 공유 점군과 새 depth 점군 양쪽으로 경로를 다시 검사한다. 모두 통과하면 후보 생성·경로 탐색을
반복하지 않고 준비된 경로를 실행한다. 검증 뒤에만 현재 관측을 실행 계획에 연결하며 원래 관측과 계획 출처도 보존한다.
위치·시작 자세·설정·충돌 검사 불일치나 선행 계산 실패 시 새 장면에서 SAM3·후보 생성·계획을 다시 수행한다.
선행 계산은 `--all --move`에서 사용한다. `--no-move`는 한 장면 미리보기이며, `--no-lookahead`로 회차별 재계획을 선택할 수 있다.
`lookahead/NNN/`에 입력·계획·처리 시간과 실패 원인, 회차 `pick.json`의 `lookahead`에 재사용 여부와 검증 시간을 기록한다.
검증에서 거절한 계획은 회차의 `lookahead-rejected/`에 남긴다. 남은 선행 계산은 종료·오류·Ctrl+C에서 정리한다.

작업 범위·지지면과 로봇을 제외해 대상을 제한하고, 연속 모드에서는 기존 설치 모델의 바구니 영역도
저장된 park의 `tray_yaw_deg`로 회전해 대상에서 제외한다. 바구니 관측점과 다른 물체는 충돌 지도에 남는다.
제외 영역은 `batch.json`과 각 회차의 `pipeline/prompt-detection.json`에 기록한다.

이전에 검출한 대상의 투하·복귀가 모두 확인되고, 유효한 새 관측에서 대상이 연속 2회 없을 때
`completed`로 종료한다. 처음부터 검출이 0개면 빈 장면으로 단정하지 않고 `incomplete`와
`no_initial_detections`를 기록한다. 검출했던 미처리 물체가 영상에서 사라져도 대상 목록에 유지하며,
빈 관측이 반복되면 `previous_targets_missing`으로 종료한다. 대상은 베이스 좌표 중심 30 mm 이내로 대응하고,
`batch.json`의 `target_inventory`·`remaining_objects`에 전체 대상과 미처리 목록을 남긴다.
RGB 검출은 있지만 깊이가 없거나
점군이 너무 크면 빈 장면으로 처리하지 않는다. 계획 불가 물체만 남거나 반복 상한에 도달하면
`incomplete`와 남은 대상·원인을 기록하고 CLI 종료 코드 2를 반환한다.
기본 상한은 투하 100회(`--max-picks`), 같은 중심 30 mm 이내 대상의 시도 2회(`--max-object-attempts`)다.
같은 위치의 대상이 투하 후 다시 검출되어도 시도 횟수에 포함하므로 계속 재선택하지 않는다.
실행·투하·복귀 오류와 Ctrl+C에서는 다음 촬영·집기를 시작하지 않는다.

SAM3 텍스트 검출 기준의 기본값은 `--object-confidence 0.05`다.
RealSense RGB 하단에 보이는 그리퍼 양쪽과 로봇 베이스는
[`config/realsense_rgb_exclusion.json`](config/realsense_rgb_exclusion.json)의 고정 픽셀 다각형으로 제외한다.
현재 D435 시리얼 `REPLACE_WITH_DEVICE_SERIAL`의 640×480 영상 기준이며, 경계에는 3픽셀 여유를 둔다.
동일한 4:3 해상도는 비례 적용하고, 다른 화면 비율은 잘못된 위치를 가리지 않도록 선택을 중단한다.
SAM3 입력에서 해당 픽셀을 가리고, 결과 RGB 마스크·보정으로 대응한 native-depth 마스크·파지 점군에서도 제거한다.
영역의 절반 이상이 로봇 제외 픽셀인 SAM3 후보는 외부에 작은 조각이 남아도 전체 제외한다.
이 규칙은 자동 텍스트·깊이 후보·클릭 선택·`sam3-live`에 적용되며, 충돌 지도에서 물체를 지우는 용도로 쓰지 않는다.
실행 폴더의 `pipeline/rgb-exclusion-overlay.png`에서 회색 제외 영역을 확인할 수 있다.
`rgb-exclusion.png`는 이진 RGB 마스크, `rgb-exclusion.npz`는 RGB/native-depth 제외 마스크,
`rgb-exclusion.json`은 적용한 설정·해시·픽셀 수다. SAM3 진단 목록에는 `고정 로봇 픽셀 제외`로 표시한다.

`--all`은 `--drop-bin`과 기본 `--stop-after grasp`를 요구하며 클릭 선택·수동 박스와 함께 사용할 수 없다.
`--no-move`는 한 장면의 물체 분할·거리 순서와 첫 실행 가능 계획까지만 확인한다. 투하·복귀와 반복 이동은 수행하지 않는다.
저장 영상은 `--no-move --snapshot ...`으로 확인할 수 있으며, 연속 실제 실행에 저장 영상을 재사용할 수 없다.

루트 `batch.json`·`pick.json`에 전체 상태와 활성 회차를 기록하고, `cycles/000/`, `cycles/001/` 등에
각 촬영·계획·실행 기록을 보관한다. 각 회차의 `pipeline/objects.png`에는 물체별 거리 순위를 표시한다.
3D 뷰어는 현재 회차를 따라가며, 이전 회차는 `curobo-grasp review-run 실행폴더/cycles/000`으로 열 수 있다.

`--prompt` 또는 `--all`에서는 **SAM3 2D 분할 화면도 별도 브라우저 창/탭으로 자동으로 연다.**
첫 화면에는 **RGB 이미지 위에 물체별 반투명 색상 마스크와 후보 번호·점수를 직접 겹쳐 크게 표시**한다.
`M1`, `M2`는 SAM3 마스크 후보 번호이고 이미지와 후보 목록에 같은 번호를 쓴다. 최종 파지 대상 이미지에는
`M3 / #1`처럼 원래 마스크 번호와 거리순 파지 순서를 함께 표시한다. 번호는 촬영 회차마다 부여한다.
원본·최종 대상 비교와 점수·제외 이유 표는 아래의 접힌 항목을 열어 확인한다.
검출 0개나 오류로 명령이 종료돼도 화면은 남으며, 연속 파지 중에는 현재 회차의 새 촬영으로 자동 갱신한다.
이 화면은 확인/선택 버튼이 없는 읽기 전용 진단 화면이며, 화면을 여는 것이 실제 실행을 일시 정지시키지는 않는다.

낮은 점수 후보(기본 0.05 초과)도 처음부터 마스크 이미지에 표시하며, 검출 기준 미달은 빨간 윤곽선으로 구분한다.
`검출 기준 통과 마스크만 보기`를 켜면 현재 파지 기준을 통과한 마스크만 표시한다.
낮은 점수 후보는 화면에만 추가되며, 파지에는 `--object-confidence`를 통과한 마스크만 전달한다.
계획/실행에 전달하는 마스크와 진단용 마스크를 분리해 같은 SAM3 추론에서 저장한다.
시각화와 계획만 먼저 보려면 다음 명령을 사용한다.

```bash
curobo-grasp pick-rgbd --all --drop-bin left --no-move
# 저장된 실행의 분할 화면 다시 열기 (촬영·모델 추론·구동 없음)
curobo-grasp review-segmentation runs/실행폴더
```

분할 화면 주소는 터미널과 루트 `prompt-viewer.json`에 기록한다. `--no-view`는 3D와 2D 화면을 모두 생략한다.
각 회차의 `pipeline/prompt-raw.png`, `prompt-low-confidence.png`, `prompt-accepted.png`,
`prompt-review.json`에 화면·마스크별 점수와 제외 결과를 저장한다. 이전 버전 실행에는 낮은 점수 후보가
저장돼 있지 않으므로 해당 기록에서는 저장된 마스크만 표시한다.

cuRobo는 별도 로컬 프로세스에서 초기화·워밍업한 뒤 다음 실행에 재사용한다. 첫 실행은 워밍업 시간이 필요하다.
요청마다 새 ESDF를 전달하며, 로봇 모델·URDF·계획 코드·속도 설정(명령별 배율 포함)·ESDF 격자 크기가 바뀌면 캐시를 갱신한다. 20분 동안 요청이 없으면 종료한다.
`pipeline/pipeline.json`의 `planning_service.reused`, `planner_initialization`, `planner_search`로 재사용 여부와 시간을 확인한다.

```bash
curobo-grasp planner-service status
curobo-grasp planner-service stop
```

계획 서비스는 로봇 제어 기능을 갖지 않으며, 실제 이동과 실행 검사는 기존 실행 프로세스에서 처리한다.
`pick-rgbd` CLI는 기본 실제 실행이며 `--no-move`로 계획만 확인한다.

`--closing-noise-tolerant`는 이전 닫힘 스윕용 옵션이며 새 그리퍼 검사 기준에는 영향을 주지 않는다.

| 옵션 | 용도 |
| --- | --- |
| `--move` / `--no-move` | 실제 집기 실행이 기본. `--no-move`는 계획·검사만 수행 |
| `--select` / `--no-select` | 화면 클릭 선택이 기본. `--no-select`는 자동 물체 선택 |
| `--prompt object` | SAM3 텍스트 기반 다중 물체 검출, 클릭 생략 |
| `--all --drop-bin left` | 가까운 실행 가능 물체부터 집기·투하·복귀·재촬영 반복 |
| `--lookahead` / `--no-lookahead` | 실제 연속 파지 중 다음 물체 선행 계산 사용(기본) / 회차별 새 계획 |
| `--speed-scale 4` / `--speed-scale 2` | 새 pick 기본 속도 / 이전 pick 속도 |
| `--object-confidence 0.05` | SAM3 텍스트 검출 기준, 기본 0.05 |
| `--max-picks 100` / `--max-object-attempts 2` | 연속 모드의 전체 투하·같은 위치 대상 시도 상한 |
| `--park-pose-file 파일.json` | 연속 모드의 저장된 촬영/복귀 자세 지정 |
| `--closing-noise-tolerant` | 이전 닫힘 검사와의 명령 호환용. 새 그리퍼 검사에는 미적용 |
| `--stop-after approach` | 물체 앞의 접근 위치까지만 요청 |
| `--stop-after grasp` | 접근·하강 후 닫기, 기본값 |
| `--stop-after lift` | 닫은 후 들기까지 요청, 파지 물체 충돌 검사 추가 필요 |
| `--snapshot runs/capture-01/raw/snapshot.npz` | 새 촬영 대신 저장된 RGB-D 사용. 계획만 확인하려면 `--no-move` 추가 |
| `--fast` / `--no-fast` | native GraspGenX가 기본. `--no-fast`는 일반 추론. 최초 빌드는 `bash tools/build_native.sh` |
| `--max-age 120` | 촬영 유효시간 초 단위. 기본 120초 |
| `--threshold 0.7` | 선택적 점수 제한. 생략 시 점수로 후보를 제거하지 않음 |
| `--out runs/pick-01` | 결과 경로 직접 지정. 기존 폴더는 덮어쓰지 않음 |

계획도 `--stop-after`에 지정한 구간까지만 계산한다. 접근 거리는 80, 60, 40 mm 순서로
시도하며, 최종 파지 IK에서 접근 IK를 구해 손목 관절 분기가 불필요하게 뒤집히는 것을 줄인다.
각 시도의 접근 목표, IK 결과, 실패 단계와 성공한 부분 경로는 후보 폴더의
`planning-diagnostics.json` 안 `attempts`에 보존한다. 모든 시도는 동일한 충돌 지도와
전체 로봇 링크의 충돌 검사를 사용한다.
cuRobo의 ESDF·바닥·자기 충돌 검사는 그리퍼 추가 검사와 별개로 유지한다.
| `--no-view` | 브라우저 없이 후보·진단 데이터만 저장 |
| `--view-port 8091` | 뷰어 포트 지정. 기본값은 사용 가능한 로컬 포트 |

기본 설정은 `calibration/physical_setup_floorfit_urdf_old_20261125.json`, `handeye_floorfit_urdf_old_20261125.json`,
`../piper_realsense/config/mobile.toml`과 `models/physical_urdf_old_20261125/piper_physical.yml`이다.
새 보정의 `T_E_C`에 사용자가 제공한 행렬 숫자를 그대로 보존한다.
`official_old_urdf_FK(q_read) @ T_E_C`를 사용하며, J2 −2° / J3 +2° 추가 오프셋은 적용하지 않는다.
플래닝·로봇 마스킹·시각화는 같은 구형 관절 체인을 사용하고, 실행 명령은 엔코더 각도 그대로 보낸다.
JSON의 1280×720 컬러 K는 보정 당시 기록이다. native depth 변환은 촬영 파일의 depth intrinsics와
같은 장치의 depth-to-color extrinsics를 사용한다.
다른 팔은 `--setup`, `--handeye-file`, `--mobile-config`, `--robot`을 모두 맞춰 지정한다.
모델에 기록된 TCP 변환과 촬영 관절각을 자동 사용한다. 전체 옵션은 `curobo-grasp pick-rgbd --help`.
자동 선택은 depth의 평면 추정과 3D 군집 분리를 사용하며 물체 종류 이름은 구분하지 않는다.
`--box`, `--seed`, `--support-z`는 문제를 분석할 때 자동 선택을 수동으로 바꾸는 선택 옵션이다.

기존 CAD 보정으로 되돌려 확인하려면 보존된 설정 세트를 함께 지정한다.

```bash
curobo-grasp pick-rgbd --no-move \
  --setup calibration/physical_setup_cad_gap3mm_test.json \
  --handeye-file calibration/handeye_cad_gap3mm.json \
  --robot models/physical_cad_gap3mm_test/piper_physical.yml
```

이전에 만든 URDF FK + `[0, -2, 2, 0, 0, 0]°` 설정도 보존했다. 연구원이 사용한 URDF와의 일치 여부를
확인한 뒤 비교할 때는 해당 세트를 명시한다.

```bash
curobo-grasp pick-rgbd --no-move \
  --setup calibration/physical_setup_floorfit_20261125.json \
  --handeye-file calibration/handeye_floorfit_20261125.json \
  --robot models/physical_floorfit_20261125/piper_physical.yml
```

## 결과와 오류 확인

저장된 성공·실패 실행은 장치를 열지 않고 다시 볼 수 있다.

```bash
curobo-grasp review-run runs/<실행폴더>
# 전체 상위 후보의 이미지로 내보내기
curobo-grasp review-run runs/<실행폴더> --export /tmp/grasp-candidates.png
```

뷰어는 `127.0.0.1`에 바인딩한다. 원격 SSH 환경은 해당 포트를 터널링해서 연다.
기존 실행에는 최종 후보만 남아 있어 원본 100개와 반환 IK 관절각이 없을 수 있으며 화면에 `미기록`으로 표시된다.
새 실행에는 사용한 YAML·URDF 설정도 `pipeline/model/`에 보존한다. STL mesh 경로는 원래 로컬 자산을 사용한다.
뷰어가 없는 새 환경에서는 `pip install -e '.[viewer]'`로 설치한다.

| 파일 | 내용 |
| --- | --- |
| `rgb.png` | 촬영 RGB 원본. `영상 / 목록` 탭에서도 확인 가능하며 native depth와 픽셀 좌표는 다름 |
| `depth.png`, `pipeline/selected_depth.png` | 실제 입력 depth와 자동 선택한 물체 영역 |
| `pipeline/selection.json` | 자동 검출 후보, 선택한 물체, 후보별 파지 계획 실패 사유. 검출 실패 시 깊이 누락·작업 영역·물체 점 개수와 추정 평면도 보존 |
| `pipeline/selected-mask.npz`, `pipeline/sam3-runtime.json` | 확정한 SAM3 RGB/native-depth 마스크와 별도 실행 환경·GPU·준비 시간 |
| `pipeline/object.npz`, `pipeline/object-cloud.json` | 후보 생성과 충돌 검사가 공유한 depth 점군·정리 후 마스크, 처리 조건·점 개수·점군 SHA256. 후보 폴더에도 보존 |
| `pipeline/candidates/000/planning-map/map.npz` | 해당 대상과 주변 15 mm 관측점을 제외한 경로용 지도 |
| `pipeline/target-exclusion.npz`, `pipeline/target-exclusion.json` | 최종 대상의 제외 마스크·점군·제외 반경과 개수. 후보 폴더에도 보존 |
| `pipeline/candidates/000/planning-error.json` | 해당 물체의 후보별 IK·경로 실패 진단 |
| `pipeline/candidates/000/raw-grasps.npz` | 같은 추론의 원본 후보·점수·원본 ID·선택된 ID·전처리 점군 (native 내부 전처리 점군은 미노출) |
| `pipeline/candidate-selection.json` | 200개 후보의 원본 ID·시선각·사전 충돌 결과, 시선 우선순위와 최대 40개 계획 순서. 후보 폴더에도 보존 |
| `pipeline/candidates/000/planning-diagnostics.json` | 진행 중에도 갱신되는 후보별 IK 관절각·오차·경로 상태 |
| `pipeline/gripper-collision.json` | 열린 그리퍼의 파지·접근·이동 여유, 대상 침투 판정과 검사 정책. 후보 폴더에도 보존 |
| `viewer.json`, `viewer.log` | 뷰어 주소·PID 및 시작 로그 |
| `pipeline/review/scene.png`, `pipeline/review/trajectory.png` | 파지 후보와 관절 궤적 그림 |
| `pipeline/grasps.npz`, `pipeline/plan.json` | 파지 후보와 계획 결과 |
| `execution-check.json` | `ready`와 실행을 막은 `reasons` |
| `pick.json`, `pipeline/pipeline.json` | 완료 단계·실패 단계·오류 |
| `execution.json` | 실제 실행을 요청해 실행부에 진입한 경우의 기록 |

`Physical input changed`는 위 `build-physical`로 갱신한다.
`Start joint...limit`는 키보드로 제한에서 떨어진 자세를 잡고 다시 촬영한다.
`No object...`, `No broad support plane...`는 작업대와 물체가 함께 보이도록 자세를 조정해 다시 촬영한다.
RGB에 물체가 보여도 depth의 해당 영역이 비어 있으면 물체 점군을 만들 수 없다.
`rgb.png`와 `depth.png`를 함께 확인한다. 3D 뷰어의 native depth에서 검정은 깊이 누락이다.
`No object points...`에는 작업면 위 12~250 mm의 사용 가능한 점 개수와 최소 100개 조건이 표시된다.
물체가 화면 하단에 잘리거나 깊이가 누락되면 물체 몸통이 중앙에 보이도록 자세·거리를 바꿔 다시 촬영한다.
`No detected object has a feasible grasp`는 자동 후보 모두에서 파지·접근 경로를 만들지 못했다는 뜻이다.
`No valid grasp IK`는 파지 위치·방향을 만족하는 관절각을 찾지 못했다는 뜻이다. 물체를 팔 쪽으로 당겨 다시 촬영한다.
`observation is ... old`는 새로 촬영한다. 촬영 후 실행 허용 시간은 기본 30초다.
`handeye...not verified`, `held-object...not...checked`는 해당 검증이 남았다는 뜻이다.
`gripper collision check failed`는 `pipeline/gripper-collision.json`의 구체적인 실패 원인을 확인한다.
새 점군·실제 궤적 검사 정책을 사용하려면 새로 계획한다.

실행 중 Ctrl-C는 현재 자세 유지로 종료하며 토크를 끄지 않는다.
전체 회귀 검사는 `python -m unittest discover -s tests -v`로 실행한다.
기존 단계별 명령은 `curobo-grasp --help`, 구현·설치 상세는 [IMPLEMENTATION.ko.md](IMPLEMENTATION.ko.md)를 참고한다.
