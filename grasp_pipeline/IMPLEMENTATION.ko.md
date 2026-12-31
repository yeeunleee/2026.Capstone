# D435 · Mapper · GraspGenX · cuRoboV2-Fast

사용자 승인 범위: SceneFields 공개 코드가 없어 D435와 cuRobo Mapper를 대안으로 사용한다.
YOLO 쓰레기/분실물 분류는 별도이며 이 패키지의 필수 의존성이 아니다.

## 물리 설정 연결 상태

`models/physical/piper_physical.yml`에 TCP +Z 115 mm, 바닥 −240 mm,
80 mm 개방, D435 본체와 STEP 마운트를 반영했다. `execute-plan`으로
기존 PiPER SDK를 연결했고 CPU 테스트 18개가 통과했다. 실제 구동 및 새 모델의
GPU 경로 계획은 이번 작업에서 수행하지 않았다. 독립 보정·형상 검증은 미완료이며,
닫힘 경로 및 파지 물체의 lift 충돌검사가 없어 실제 파지/들기는 아직 차단된다.
자세한 명령과 제한은 `PHYSICAL_TEST.ko.md` 참조.

## 단계

1. 독립 Thor/CUDA 13 환경, 공식 소스·가중치 고정, GPU 확인
2. SAM3 RGB 선택 → RGB 마스크 경계 축소 → depth 이상값 제거 → 2.5 mm 관측 점군 생성.
   동일 점군을 후보 생성·그리퍼 대상 충돌 검사에 공유하며, TSDF/ESDF는 장면 지도와 경로 계획용으로 유지
3. GraspGenX 확산 후보 200개(기본 점수 제한 없음) → 요청 구간의 메시 필터 → 시선각 60° 미만 우선·그룹 내 점수순 → 최대 40개 cuRobo 검증.
   원본 후보 ID·시선각·필터 결과·검증 순서를 보존하고 첫 성공에서 중단
4. PiPER 충돌 모델 및 cuRobo RRT/B-spline/TimeOpt 계획, 궤적 저장·시각화
5. monotonic 시간표에 따른 관절 명령 전송과 구간 끝 도착 확인, 매 명령의 통신·경로 추종 검사.
   `config/motion.toml`의 0.2 rad/s·10% 설정을 계획과 실행에 공유하며, 상주 cuRobo 프로세스는 새 ESDF로 갱신해 재사용
6. 단일 파지에서 운반·놓기·제한된 재시도로 확장, 성능 및 결과 기록

## 현재 외부 전제조건

- 기존 handeye.json은 verified=false. TCP는 새 physical 모델의 `grasp_tcp`로 반영했다.
- 기존 URDF의 effort=100은 실측 PiPER 토크 제한으로 사용할 수 없음.
- 공개 piper_hand는 70 mm, physical 충돌 모델은 80 mm. 실물과 파지 프레임 대조 필요.
- 손목 카메라/마운트는 도면 기반 배치 완료. 케이블 형상과 주변 고정물은 미포함.
- 위 입력이 없는 상태의 계획은 오프라인 검토용이다. 실행 가능 상태로 표시하지 않는다.

## 고정 버전

- cuRobo: 8991ec140f1f03cca2725118575c857aa3aef70e
- GraspGenX: 44eb1d77d6d27bc97ee361e3afb717a2115e30a9
- GraspGenXModel: 7c834043c11a11417e31d6d5ea9355801e40a2c1
- gripper_descriptions: 19a03c00d19aeaf052d0f6801f0041982d676e8a

검증 결과와 실제 실행 명령은 README.ko.md와 runs/에 기록한다.
