# Scout Mini × PiPER

<p align="center">
  <a href="docs/system.png"><img src="docs/system.png" alt="Scout Mini, PiPER, RealSense D435, Jetson Thor와 수거 바구니 배치" width="340"></a>
</p>

Scout Mini에 PiPER 로봇 팔과 RealSense D435를 달아 만든 캡스톤 프로젝트입니다. 사용자 웹에서 작업을 요청하고, 관제 화면에서 로봇 상태와 진행 상황을 확인할 수 있습니다.

## 시연 영상

[![Scout Mini와 PiPER 전체 시스템 시연](docs/demo/whole-system-cover.jpg)](docs/demo/whole-system-demo.mp4)

[전체 영상 보기 (1:26)](docs/demo/whole-system-demo.mp4)

## 주요 기능

- **주행** · 저장 지도에서 로봇 위치를 확인하고 Nav2로 목적지까지 이동합니다.
- **수거** · RGB-D 영상으로 물체를 찾고, 팔로 집어 분류 결과에 맞는 바구니에 넣습니다.
- **배달** · 사용자가 물건을 싣고 출발을 누르면 등록한 장소로 이동합니다. 도착해 멈추면 웹에 배달 완료가 표시됩니다.

## 코드 구성

| 디렉터리 | 역할 |
| --- | --- |
| [robot_stack](robot_stack/) | 사용자 웹, 관제, 주행, 수거·배달 미션 |
| [grasp_pipeline](grasp_pipeline/) | GraspGenX 파지 후보 생성, cuRobo 경로 계획, PiPER 파지 실행 |
| [piper_realsense](piper_realsense/) | PiPER 팔·그리퍼와 RealSense 제어 |
| [rgbd_capture](rgbd_capture/) | RGB-D 촬영, 좌표 변환, 카메라 보정 |

## 설치와 실행

Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, Jetson Thor 환경을 기준으로 개발했습니다.

[설치·실행 가이드](SETUP.md) · [외부 의존성과 라이선스](THIRD_PARTY.md)
