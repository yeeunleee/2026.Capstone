# 고정 베이스 PiPER 파지

손목 D435의 RGB-D에서 수거 대상 범주와 mask를 얻고, 물체 점군으로 top-down
파지 후보를 생성하는 독립 Python 패키지다. hand–eye/TCP 보정, FK·IK,
장면·로봇 근사 형상의 충돌 확인, PiPER 단일 파지 실행과 결과 기록을 포함한다.

## 현재 실행 가능한 것

현재 계정에 `.venv`를 만들고 코어 패키지를 editable로 설치했다.
이 환경은 호스트의 NumPy·SciPy·OpenCV를 읽는 `--system-site-packages` 환경이다.
기존 `piper_realsense` 가상환경은 수정하지 않았다.

```bash
cd ~/capstone_release
source rgbd_capture/activate.sh
fixed-grasp doctor
fixed-grasp demo
```

`demo`는 카메라와 CAN을 열지 않는다. **합성 RGB-D와 정답 mask·범주**를 사용하여
점군 → 파지 후보 → 좌표 변환 → IK·충돌 검사 → 경로 저장을 실행한다.
실제 물체 인식 성능이나 실제 로봇의 파지 성공을 검증하는 데모는 아니다.

출력된 `runs/<실행시각>/report.html`을 브라우저로 열면 mask, 회전·확대 가능한
점군, TCP 경로를 확인할 수 있다. `scene.ply`, `snapshot.npz`, `plan.json`,
`result.json`도 함께 저장한다. HTML은 같은 디렉토리의 PNG를 읽는다.
새 실행은 별도 디렉토리를 만들며, 기존 실행 결과를 덮어쓰지 않는다.

데모를 다시 재생하려면 `<run>`을 출력된 디렉토리로 바꾼다.

```bash
fixed-grasp replay <run>/snapshot.npz --recorded-detections --plan \
  --calibration-dir <run> --allow-synthetic
```

## 새 환경 설치와 실제 입력 준비

새 환경에서는 Python 3.12 이상과 NumPy·SciPy·OpenCV가 필요하다.
호스트에 코어 라이브러리가 이미 있다면 다음 방식으로 코드를 설치할 수 있다.

```bash
python3 -m venv --system-site-packages rgbd_capture/.venv
rgbd_capture/.venv/bin/python -m pip install --no-deps --no-build-isolation -e ./rgbd_capture
```

완전히 격리한 환경에서 의존성까지 설치하려면 일반 venv를 생성한 후
`python -m pip install -e ./rgbd_capture`를 사용한다.
실제 RealSense·PiPER 통신 라이브러리는 새 환경에 설치한다.

```bash
python -m pip install -e './rgbd_capture[hardware]'
```

현재 새 환경에는 Torch, Ultralytics, hardware extra와 실제 가중치를 설치하지 않았다.
Jetson AGX Thor에서 GPU를 사용하려면 설치된 JetPack/CUDA와 맞는 NVIDIA 지원
Torch 빌드를 먼저 설치·검증하고, Ultralytics를 같은 환경에 설치한다.
`torch.cuda.is_available()`와 작은 텐서 연산을 확인한 뒤 device를 `"0"`으로 바꾼다.
범용 PyPI Torch를 설치했다는 이유만으로 Jetson GPU가 지원되는 것은 아니다.

```bash
python -m pip install -e './rgbd_capture[vision]'
```

`config/grasp.toml`의 weights 경로에 로컬 segmentation 가중치를 둔다.
기본 경로는 `models/yolo11n-seg.pt`이고, 모델은 설정으로 교체할 수 있다.
자동 다운로드는 하지 않는다. 범주 이름은 선택한 모델의 이름과 정확히 맞춰야 한다.
기본 허용 범주는 `bottle`, `cup`, `cell phone`이며, 기본 모델이 지원하지 않는
지갑·휴지 등은 별도의 학습 가중치가 필요하다.

실제 코드 경로는 다음과 같다.

1. native depth 점군 생성 → SDK의 depth→color 외부 파라미터 적용.
2. RGB texture 좌표로 점과 mask 대응, 가려진 점과 무효 Depth 제거.
3. 범주·수거 규칙으로 대상 선정, 물체 점군 생성.
4. 보정값과 촬영 시점 관절값으로 베이스 좌표계 변환.
5. 파지 후보·IK·관절 경로·충돌 검사.

RGB와 native depth 영상의 같은 픽셀을 직접 짝짓지 않는다.
거리 단위는 m, 각도는 rad이다. `T_A_B`는 B 좌표를 A 좌표로 바꾸는 행렬이다.

## 실제 카메라 관측

이하 장치·보정 명령은 가상환경 활성화 후 프로젝트 디렉토리에서 실행한다.

```bash
cd ~/capstone_release/rgbd_capture
```

장치 식별값은 `paths.mobile_config`가 가리키는 기존 `mobile.toml`에서 읽는다.
기본값은 D435 `REPLACE_WITH_DEVICE_SERIAL`과 기존 PiPER USB-CAN 어댑터다.
경로는 설정 파일 위치를 기준으로 해석한다.

```bash
# RGB-D 기록만: 팔에 연결하지 않음
fixed-grasp capture

# 범주·mask·카메라 좌표계 점군 기록: 팔에 연결하지 않음
fixed-grasp live

# 팔을 정지시킨 상태에서 촬영 시점 관절값도 함께 기록
fixed-grasp capture --with-robot
```

`live`는 한 번 관측하여 파일을 저장한다. 별도의 상시 서버를 열지 않는다.
기존 `wrist-preview`와 동시에 같은 카메라를 열지 않는다.
`capture --with-robot`, `pivot-add`, `live --plan`은 피드백을 조회하며 모터를 활성화하지 않는다.
CAN은 기존 도구로 설정하고, 키보드 조작 프로그램은 종료한 후 사용한다.

## hand–eye 보정

실측 보정은 사용자가 선택한
[`agilexrobotics/handeye_calibration_ros`](https://github.com/agilexrobotics/handeye_calibration_ros)의
`eye_in_hand` 모드로 수행한다. 손목 D435는 팔에 고정하고 ArUco 마커는 작업대에 고정한다.
ROS 패키지는 별도 `../calibration_ros_ws`에 준비했으며, 현재 Jazzy에서 빌드·import를 확인했다.
실제 ROS 카메라·PiPER·ArUco 수신과 사용자 20자세 수집·결과 저장까지 완료했다.
가져온 결과는 정확도 확인 중이며 `verified=false`다.
설치 상태, 토픽·프레임 확인, 수집·계산 순서는
[`calibration/HANDEYE.ko.md`](calibration/HANDEYE.ko.md)에 정리했다.

ROS가 저장한 `*_calibration.json`을 다음 명령으로 파지 코드에 가져온다.
경로는 실제 결과 파일로 바꾼다.

```bash
fixed-grasp handeye-import /path/to/2026-11-05_15-00-00_calibration.json \
  --mode eye_in_hand --camera-serial REPLACE_WITH_DEVICE_SERIAL
```

`position`(m)과 `orientation`(xyzw quaternion)을 `T_E_C`로 변환하며,
카메라 시리얼·광학 프레임·로봇 모델 해시·원본 파일 해시를 함께 저장한다.
ROS 끝단이 로컬 FK의 E와 다르거나 마커 pose가 color optical 기준이 아니면
실측 프레임 변환을 `--frame-transforms`로 지정한다.

가져오기만 한 결과는 `verified=false`이다. ROS 계산에 사용하지 않은 고정 보드 관측을
`--validation-samples`로 주면, **가져온 행렬을 재계산하지 않고** 보드의 베이스 좌표가
유지되는지 검사한다. 기본 허용 오차는 위치 RMS 5mm·회전 RMS 1°다.
독립 검증용 체커보드 수집 명령과 JSON 형식도 위 문서에 있다.
기존 `handeye-fit`은 별도 오프라인 도구로 남아 있으며 선택한 ROS 보정 경로에서는 호출하지 않는다.

가져온 결과를 전체 장면으로 확인하려면 ROS 카메라·PiPER·ArUco·미리보기 노드를
종료한 뒤 다음을 실행하고 [로컬 화면](http://localhost:8765)을 연다.

```bash
fixed-grasp view --inspect-handeye --hz 3 --port 8765
```

실제 관절값으로 로봇을 표시하고, RGB-D 점군·카메라 시야·80mm ArUco ID 582를
가져온 hand-eye로 로봇 베이스 좌표계에 겹친다. 마커와 카메라 장착은 고정한다.
팔을 멈추고 **현재 마커를 기준으로 고정**을 누른 뒤 팔 자세를 수동으로 바꾼다.
각 자세에서 1~2초 멈춰 노란 현재 마커와 청록색 점선 기준의 차이를 확인한다.
**마커 확대**, **전체 보기**, 로봇·점군 표시 선택을 사용할 수 있다.
시각화는 `verified`를 변경하지 않는다. 자세를 바꿨을 때 고정 마커가 움직여 보이는지
살펴보는 검사이며, 한 자세에서 겹쳐 보이는 것만으로 정확도가 확인되지는 않는다.

## TCP 보정

그리퍼 TCP 위치가 고정 기준점에 닿게 서로 다른 플랜지 자세를 수동으로 만든다.
각 자세에서 다음 명령으로 플랜지 자세를 기록한다.

```bash
fixed-grasp pivot-add --samples calibration/tcp_samples.json
```

최소 12자세에서 기록한 후, **직접 측정한 플랜지→그리퍼 축 방향**을 지정한다.
`--rpy-rad`는 xyz Euler 각도로, `R = Rz(yaw) Ry(pitch) Rx(roll)`이다.
G의 x는 그리퍼가 닫히는 축, z는 물체를 향하는 접근 축이며 원점은 손끝 중앙이다.

```bash
fixed-grasp tcp-fit calibration/tcp_samples.json --rpy-rad <roll> <pitch> <yaw>
```

pivot fitting은 TCP의 translation을 구하며 회전을 추정하지 않는다.
검증 결과와 `T_E_G`를 `calibration/tcp.json`에 저장한다.
hand–eye 결과, TCP 결과, 로봇 모델이 모두 일치해야 계획을 생성한다.
실제 보정 파일이 없을 때 임의의 항등행렬을 대신 사용하지 않는다.

## 계획과 한 번 파지

`config/grasp.toml`에서 베이스 기준 작업 영역, 지지면 z, PiPER·Scout·고정물의
박스 형상, 링크 반경, 그리퍼 크기, 손목 카메라 크기를 실측하여 설정한다.
지지면은 베이스 z축에 수직인 수평면으로 가정한다.
지원하지 않는 범주, 너무 얇거나 큰 물체, IK 불가, 경로 충돌은 거절한다.
범용 우회 경로 계획은 하지 않는다.

```bash
# 실제 보정값이 준비된 뒤: 팔 명령 없이 계획·시각화
fixed-grasp live --plan

# 저장 프레임을 다시 계획: 모터에 연결하지 않음
fixed-grasp replay <run>/snapshot.npz --recorded-detections --plan
```

충돌 검사는 링크 capsule, 손가락·palm box, 카메라 sphere, 관측된 장면 점군,
지지면과 실측 장애물 box를 사용한다. 파지 뒤에는 지지면까지 확장한 물체 envelope도
이동시켜 확인한다. 실제 mesh 기반 검사가 아니며, 카메라에 가려진 공간은 복원하지 않는다.
촬영 시점 관절값·그리퍼 폭으로 로봇 자체에 해당하는 장면 점을 제거하므로,
근사 형상과 실제 장착 위치를 맞춰야 한다.
현재 범위는 실측하고 확인한 단순 작업 공간이다.
형상과 작업 영역을 검증한 후에만 `geometry_verified`, `workspace_verified`를 true로 설정한다.

```bash
fixed-grasp live --execute
```

`--execute`는 새 live 프레임으로 계획한 한 번의 파지만 실행한다.
replay나 합성 보정 결과는 실제 실행에 사용할 수 없다.
실행 전에 최신 피드백, SDK와 로컬 모델의 FK, 실제 관절 제한, 대상 위치를 확인한다.
pre-grasp에서도 다시 관측하여 새 장애물을 경로 검사에 반영한다.
닫기 후의 그리퍼 폭과 들어 올린 물체의 영상·3D 위치가 모두 맞아야 성공으로 기록한다.
영상에서 가려져 확인되지 않으면 결과는 `unknown`이다.
실패 재시도와 수거함 투하는 포함하지 않는다.

실행 속도는 최대 10%, 힘은 최대 1N으로 제한한다. 관절 목표마다 실제 도달을 기다린다.
중단·오류 시 유효한 피드백을 얻을 수 있으면 현재 자세 유지 목표를 보낸다.
프로그램 종료 시 자동으로 토크를 해제하지 않는다.
통신 단절 상태에서 소프트웨어만으로 물리적 정지를 보장할 수는 없다.

## 개발 검증

```bash
cd ~/capstone_release/rgbd_capture
.venv/bin/python -m unittest discover -s tests -v
```

테스트는 실제 CAN·카메라를 열지 않는다. `VALIDATION.ko.md`에 검증 범위와
확인하지 않은 항목을 기록했다. 합성 데모의 시간은 실제 신경망 추론·파지 latency와 구분한다.
