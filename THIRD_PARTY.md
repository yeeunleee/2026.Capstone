# 외부 소스와 모델

[upstream.repos](upstream.repos)는 현재 파이프라인에서 사용한 외부 소스의 저장소와 커밋을 기록합니다. 각 프로젝트의 라이선스와 모델 다운로드 조건은 해당 저장소에서 확인할 수 있습니다.

| 포함한 항목 | 출처 및 라이선스 파일 |
|---|---|
| 관제 Scout Mini 3D 모델 | [scout_ros2](https://github.com/agilexrobotics/scout_ros2), [라이선스](licenses/scout_ros2.LICENSE) |
| PiPER 링크·그리퍼 형상 | [AgileX 모델 라이선스](licenses/agilex_piper_models.LICENSE), [시각 모델 출처](rgbd_capture/models/piper_visual/manifest.json), [동봉 라이선스](rgbd_capture/models/piper_visual/LICENSE) |
| 관제 바스켓 모델 | [원본 커밋과 경로](robot_stack/control_center/planning/raskog/source.json), [라이선스](robot_stack/control_center/planning/raskog/LICENSE) |
| three.js | [동봉 라이선스](robot_stack/arm_default/assembly/three-LICENSE.txt) |

YOLO-World, GraspGenX, SAM3와 재위치추정 모델의 가중치는 설치 시 각 원본 출처에서 준비합니다.

현장 통합에 사용한 [Scout 드라이버 패치](patches/scout_ros2.patch)와 [GraspGenX 패치](patches/GraspGenX.patch)는 고정한 원본 커밋에 적용합니다.
