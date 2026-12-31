# 로봇 통합 스택

Scout Mini + PiPER 주행·위치추정·탐지·파지 통합 작업 폴더. 각 폴더의 상세는 그 폴더의 README를 본다.

## 실행 중심 (systemd 사용자 서비스)
| 서비스 | 실행 파일 |
|---|---|
| `scout-dashboard` (관제실 8080) | `control_center/run.bash` |
| `scout-camera` (D435) | `control_center/camera.bash` |
| `scout-planner` | `control_center/planning/start-planner.bash` |

## 폴더
| 폴더 | 역할 |
|---|---|
| `user_web/` | 사용자 웹. 채팅·음성 요청, 수거 및 배달 화면 |
| `brain/` | 웹 요청 처리, MCP 로봇 스킬, 배달 상태 확인. 관제 HTTP API로 명령을 전달 |
| `control_center/` | 웹 관제실. `server.py`는 HTTP/ROS 진입점, `operator_api.py`는 화면과 조회 API, `operator_controller.py`는 관제 상태와 명령 처리 |
| `control_center/missions/` | 목표점 주행(`point_navigation.py`), 물체 접근(`object_approach.py`), 단일 대상 수거(`target_collection.py`), 정차 중 분류·수거(`stationary_sort.py`) |
| `nav2_baseline/` | Nav2 주행 파이프라인과 안전 게이트(`drive_gate.py`), 저장 지도 위치추정 시작(`localize.py`) |
| `slam_stack/` | RTAB-Map RGB-D SLAM, 바퀴+영상 odometry, 입력 검사. 지도는 `slam_stack/maps` |
| `localization_runtime/` | 저장 지도 재위치추정(CricaVPR + EfficientLoFTR + PnP). odometry 사전정보 방식 시제품과 평가 포함 |
| `relocalization_benchmark/` | 위 런타임이 쓰는 모델·스크립트·지도 내보내기 (이름은 benchmark지만 런타임 의존) |
| `slam_benchmark/` | 위 런타임의 Python 환경(`.venv`)과 LightGlue (런타임 의존) |
| `arm_default/` | PiPER 기본 자세 복귀 경로(cuRobo) |
| `arm_action_ws/` | ROS 2 Action `/arm/return_to_default` 인터페이스 |
| `detection_skill/` | YOLO-World + yolo_ros RGB-D 탐지 |
| `grasp_skill/` | ROS 2 Action `/skills/grasp` (grasp_pipeline 스냅샷) |
| `robot_integration/` | 통합 상태 감시와 bringup |
| `scout/` | Scout Mini 드라이버, CAN 스크립트, 공통 `activate.bash` |
| `diagnostics/` | 진단 스크립트와 측정 결과(여러 스크립트가 여기에 기록) |
| `not_used/` | 더 이상 쓰지 않는 것. 원래 위치는 `not_used/MOVED.tsv` |

설치와 장비별 설정은 [설치·실행 가이드](../SETUP.md)를 참고하세요.
