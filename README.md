# ROBOTIS Open-Source Humanoid Sim-to-Real Labs (`robotis-sim2real-labs`)

**시뮬레이션 환경과 현실의 갭(Sim-to-Real Gap)을 정량적으로 진단하고 줄이는 연구 시리즈.**  
ROBOTIS 공식 오픈소스 휴머노이드 MuJoCo 모델(`AI Worker FFW-SG2`, `AI SAPIENS K1 rev2`)을 기반으로, 접촉 물리 모델링·외란 건틀릿(Paired CRN)·구동기 지연/열부하·솔버 민감도 분석을 주기적으로 누적한다.

---

## Multi-Lab Roadmap (주기적 연구 시리즈)

| Lab | 플랫폼 (공식 MJCF) | 핵심 Sim-to-Real 주제 | 상태 |
|---|---|---|---|
| **Lab 01** | **ROBOTIS AI Worker (`FFW-SG2`)** | 편심 무게중심(Off-Center CoM) 양팔 협조 이송 + T0–T4 Paired CRN 건틀릿 + 5축 갭 민감도 스윕 | **완료** |
| **Lab 02** | **ROBOTIS AI SAPIENS (`K1 rev2`)** | 이족 휴머노이드 Push-Recovery 생존 영역(Viability Map) + 0–24 ms 구동기 지연 절벽 + DYNAMIXEL-Q 열부하($\int \tau^2 dt$) | **완료** |
| **Lab 03** | **AI Worker + AI SAPIENS 통합** | 8축 Cross-Platform Physics Fidelity/SysID Tornado 민감도 + 공식 ROBOTIS K1 `policy.onnx` RL vs DCM 모델 기반 제어기 비교 | **완료** |
| **Lab 04** | **ROBOTIS AI Worker (`FFW-SG2`)** | RGB-D 딥러닝 세그멘테이션(`TinyRGBDUNet` FP32/INT8 ONNX) + 3D 표면 피팅 6D Pose + Visual Servoing Pick-and-Place & Manipulation-Aware Vision | **완료** |

---

## Lab 01: ROBOTIS AI Worker (`FFW-SG2`) 편심 하중 양팔 협조 & Sim-to-Real 갭 검증

공식 [`ROBOTIS-GIT/robotis_mujoco_menagerie`](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie)의 `ffw_sg2.xml`을 `MjSpec`으로 동적 합성해 작업대, 고마찰 양팔 패드, 내부 편심 밸러스트(Off-Center CoM)가 포함된 토트박스 씬을 구성했다.

### 1. 핵심 결과 (Paired CRN, 5 Tiers × 6 Episodes = 30 Pairs / Controller)

- 평가 조건: `seed=42`, 목표 리프트 높이 `z >= 0.99 m` (+11 cm) 0.80초 유지, 롤 기울기 `|roll| <= 12.0°`, 접촉력 상한 `140.0 N`.
- `T4`는 에피소드 6건 중 3건에 말단 결함(`vision_freeze` 2건, `arm_l_stall` 1건)을 주입하며, 결함 발생 후 정확한 결함 라벨로 안전 중단(`abort`)해야 성공으로 판정한다.

| Controller | T0 (Nominal) | T1 (Moderate) | T2 (Adversarial CoM/Friction/Offset) | T3 (Mid-Lift Roll Impulse) | T4 (Fault Injection) | Total | Max Roll (T2/T3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0_symmetric` | 6/6 (100.0%) | 6/6 (100.0%) | 0/6 (0.0%) | 2/6 (33.3%) | 3/6 (50.0%) | **17/30 (56.7%)** | 22.3° / 20.4° |
| `v1_load_balanced` | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 3/6 (50.0%) | **27/30 (90.0%)** | 2.0° / 3.9° |
| `v2_fault_aware` | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | **30/30 (100.0%)** | **2.0° / 3.9°** |

- **통계 판정 (`results/lab01/comparisons.json`)**:
  - `v0_symmetric` vs `v1_load_balanced`: `n01 = 10, n10 = 0`, Exact McNemar `p = 0.00098 < 0.025`, `safety_regression = false` → **`BETTER`**
  - `v0_symmetric` vs `v2_fault_aware`: `n01 = 13, n10 = 0`, Exact McNemar `p = 0.00012 < 0.025`, `safety_regression = false` → **`BETTER`**

### 2. Sim-to-Real 갭 민감도 분석 (OAT Sweep on `v0_symmetric`)

동일한 `v0_symmetric` 제어기에서 5개 물리/솔버 축을 하나씩(One-at-a-Time) 흔들어 본 결과, **MuJoCo 기본 접촉 솔버 설정(`pyramidal` 콘, `impratio=1`, `noslip=0`)**이 단일 요인 중 가장 큰 롤 증가(`5.25°`)와 유지 실패를 유발했다.

![Lab 01 Gauntlet and Sensitivity](results/lab01/gauntlet_and_sensitivity.png)

![Lab 01 Bimanual Diagnostics](results/lab01/bimanual_diagnostics.png)

- Before/After 비교 영상 (`T2 ep 0`, 동일 시드에서 `v0_symmetric` -22.3° 전복·낙하 vs `v2_fault_aware` +1.9° 안정 리프트): [results/lab01/comparison_ffw_t2_before_after.mp4](results/lab01/comparison_ffw_t2_before_after.mp4)

---

## Lab 02: ROBOTIS AI SAPIENS (`K1 rev2`) Push-Recovery 생존 영역 & DYNAMIXEL-Q 열부하 분석

공식 [`ROBOTIS-GIT/ai_sapiens`](https://github.com/ROBOTIS-GIT/ai_sapiens)의 `k1_rev2/scene.xml` (37.55 kg, 23 DoF, DYNAMIXEL-Q `QC080-240` ±96.864 N·m / `QC060-200` ±47.277 N·m)을 기반으로, 비보행(non-stepping) 기립 상태에서 **Capture Point / DCM ($\xi = x + \dot{x}/\omega_n$)** 기반 발목-고관절-팔 모멘텀 푸시 리커버리 제어기(`v1_dcm_balance`)와 고정 PD 제어기(`v0_pd_fixed`)를 6×5 격자(충격량 `4–14 N·s` × 바닥 마찰 `0.35–1.00`)로 쌍체 검증했다.

### 1. 핵심 결과 (Paired 6×5 Viability Grid = 30 Pairs)

| Controller | Viability Kernel Survival | Max Recovered Impulse | Exact McNemar Verdict | Safety Regression |
|---|---:|---:|---|---|
| `v0_pd_fixed` | **10/30 (33.3%)** | 6 N·s | Baseline | — |
| `v1_dcm_balance` | **20/30 (66.7%)** | **10 N·s** | **`BETTER`** (`n01=10, n10=0, p=0.00098`) | `false` |

### 2. 구동기 지연 절벽(Latency Cliff) & DYNAMIXEL-Q 열부하

- **지연 절벽 (`J = 10 N·s, μ = 0.65`)**: `v1_dcm_balance`는 `0–4 ms` 지연에서 `6–7°` 피치로 안정 복구하지만, 제어 지연이 **`24 ms`**에 도달하면 위상 지연으로 피치가 `41.1°`까지 급등하며 붕괴한다.
- **DYNAMIXEL-Q 열부하 집중**: 발목 전략 기반 푸시 리커버리에서 전체 열부하 프록시($\int \tau^2 dt$)의 대다수가 `ankle_pitch`와 `knee`에 집중됨을 정량 확인했다.
- **후속 진단 (Lab 03 연계)**: Lab 02 격자에서 바닥 마찰(`0.35–1.00`) 열 간 결과가 동일하게 나타난 원인은 MuJoCo 기본 `max()` 마찰 결합 규칙(발바닥 충돌 geom `μ = 1.0`이 바닥 마찰을 마스킹) 때문이었으며, 이를 Lab 03의 `apply_k1_true_friction()`(바닥·발바닥 동시 스케일링)으로 진단·수정했다.

![Lab 02 Viability Map and Latency Cliff](results/lab02/viability_and_latency.png)

![Lab 02 DCM and Thermal Diagnostics](results/lab02/dcm_and_thermal.png)

- Before/After 비교 영상 (`J = 8 N·s, μ = 0.35`, 동일 조건에서 `v0_pd_fixed` 전도 vs `v1_dcm_balance` 복구): [results/lab02/comparison_k1_push_before_after.mp4](results/lab02/comparison_k1_push_before_after.mp4)

---

## Lab 03: Cross-Platform Physics Fidelity / SysID 민감도 & 공식 ONNX RL vs 모델 기반 제어기 비교

**"같은 ROBOTIS 휴머노이드 모델(`AI Worker FFW-SG2`, `AI SAPIENS K1 rev2`)에서 어떤 Sim-to-Real 물리/솔버 갭이 제어기·RL 정책을 가장 먼저 무너뜨리는가?"**

### 1. Cross-Platform 8축 SysID Tornado 민감도 (`FFW-SG2` + `K1 rev2`, 6 Paired CRN Eps/Case)

접촉 솔버 4축(`cone`, `impratio`, `noslip_iterations`, `timestep`)과 물리 갭 4축(구동기 지연 `0–30 ms`, 마찰 `0.4–1.2x`, 질량/관성 `±15%`, 강성/감쇠 드리프트 `0.7–1.2x`)을 동일 기준에서 스윕한 결과([results/lab03/cross_platform_sysid.json](results/lab03/cross_platform_sysid.json)):

| 순위 | 축 (카테고리) | FFW-SG2 생존률 변화 (최악 조건) | K1 rev2 생존률 변화 (최악 조건) | 통합 영향도 |
|---:|---|---|---|---:|
| **1** | **Solver Cone** (`elliptic` → `pyramidal`) `[SOLVER]` | **6/6 (100.0%) → 3/6 (50.0%)** (`ΔRoll +13.1°`) | **4/6 (66.7%) → 1/6 (16.7%)** (`ΔTilt +7.7°`) | **0.527** |
| **2** | **Mass / Inertia Error** (`±15%`) `[PHYSICAL]` | 6/6 (100.0%) → 5/6 (83.3%) (`mass=+15%`) | 4/6 (66.7%) → 0/6 (0.0%) (`mass=-15%`, `ΔTilt +13.9°`) | **0.348** |
| **3** | **Actuator Kp/Kd Drift** (`0.7–1.2x`) `[PHYSICAL]` | 6/6 (100.0%) → 5/6 (83.3%) (`gain=0.7x`) | 4/6 (66.7%) → 0/6 (0.0%) (`gain=1.2x`, `ΔTilt +13.7°`) | **0.341** |
| **4** | **Actuator Latency** (`0–30 ms`) `[PHYSICAL]` | 6/6 (100.0%) → 6/6 (100.0%) (`delay=30ms`) | 4/6 (66.7%) → 0/6 (0.0%) (`delay=30ms`, `ΔTilt +28.4°`) | **0.335** |
| **5** | **Integrator Timestep** (`2 ms` → `4 ms`) `[SOLVER]` | 6/6 (100.0%) → 6/6 (100.0%) (`dt=4ms`) | 4/6 (66.7%) → 0/6 (0.0%) (`dt=4ms`, `ΔTilt +7.2°`) | **0.259** |
| **6** | **Contact Friction Scale** (`0.4–1.2x`) `[PHYSICAL]` | 6/6 (100.0%) → 6/6 (100.0%) (`0.4x`) | 4/6 (66.7%) → 3/6 (50.0%) (`0.4x`/`1.2x`) | **0.058** |
| 7 | Solver `impratio` (`1, 5, 10`) `[SOLVER]` | 6/6 (100.0%) → 6/6 (100.0%) | 4/6 (66.7%) → 4/6 (66.7%) | 0.000 |
| 8 | Solver `noslip_iterations` (`0` vs `3`) `[SOLVER]` | 6/6 (100.0%) → 6/6 (100.0%) | 4/6 (66.7%) → 4/6 (66.7%) | 0.000 |

![Lab 03 Cross-Platform Tornado Sensitivity](results/lab03/cross_platform_tornado.png)

### 2. 공식 ROBOTIS K1 `policy.onnx` RL vs 모델 기반 `v1_dcm_balance` (30 Paired CRN)

공식 `third_party/ai_sapiens/ai_sapiens_sim2real/assets/k1/locomotion/velocity/walk_default/exported/policy.onnx`를 `sim2real.yaml` 및 C++ `ObservationManager`/`ActionPipeline` 스펙과 1:1 일치시켜(`obs=[1, 390]`, `actions=[1, 23]`, 비특권 관측만 사용) 6×5 격자(`J ∈ {6, 10, 14, 18, 22, 28} N·s` × 바닥·발바닥 동시 마찰 `μ ∈ {0.15, 0.25, 0.40, 0.65, 0.90}`)에서 비교했다([results/lab03/rl_vs_model_comparison.json](results/lab03/rl_vs_model_comparison.json)).

| Controller | 생존률 (`k/N`, %) | 실패 분류 (`fall_pelvis_drop` / `fall_tilt`) | 공통 생존 9쌍 평균 열부하 $\int\tau^2 dt$ | Exact McNemar 판정 | Safety Regression |
|---|---:|---|---:|---|---|
| `v1_dcm_balance` (비보행 DCM) | **9/30 (30.0%)** | `ok`: 9, `fall_pelvis_drop`: 21 | `27,624.8 N²·m²·s` | Baseline | — |
| `rl_walk_onnx` (공식 ONNX RL) | **27/30 (90.0%)** | `ok`: 27, `fall_pelvis_drop`: 3 (모두 `μ=0.15`) | **`1,862.8 N²·m²·s` (14.8배 절감)** | **`BETTER`** (`n01=18, n10=0, p=3.81e-06`) | `false` |

- **제어 아키텍처별 지연 절벽 (`J = 10 N·s, μ = 0.65`)**:
  - **중앙 토크 버스 지연 (`tau` 지연)**: `v1_dcm_balance`는 `4 ms`에서, `rl_walk_onnx`는 `8 ms`에서 붕괴(저감쇠 PD 발진으로 열부하 `2,417 → 29,419` 12배 폭증).
  - **로컬 온보드 PD 위치 명령 지연 (`q_target` 지연, 실물 DYNAMIXEL-Q 구조)**: `rl_walk_onnx`는 **`80 ms`**까지 안정 복구하며 **`100 ms`**에서 비로소 붕괴.

![Lab 03 K1 ONNX RL vs DCM Viability and Latency](results/lab03/rl_vs_model_viability_latency.png)

- Before/After 비교 영상 (`J = 18 N·s, μ = 0.65`, `v1_dcm_balance` 전도 vs `rl_walk_onnx` 보행 스텝 복구): [results/lab03/comparison_k1_dcm_vs_rl_onnx.mp4](results/lab03/comparison_k1_dcm_vs_rl_onnx.mp4) (스냅샷: [results/lab03/video_frame_preview.png](results/lab03/video_frame_preview.png))

---

## Lab 04: ROBOTIS AI Worker (`FFW-SG2`) RGB-D Perception-to-Manipulation 폐루프 검증

**"인식 추상화를 제거하고, 헤드 RGB-D 픽셀에서 직접 2D/3D 세그멘테이션·6D Pose를 추정해 회전·가림·도메인 랜덤화 조건의 양팔 Pick-and-Place를 폐루프로 수행할 수 있는가?"**

### 1. RGB-D 딥러닝 세그멘테이션(`TinyRGBDUNet`), 6D Pose 표면 피팅 & ONNX 추론 최적화

공식 `FFW-SG2`의 `head_link2`에 `head_rgbd` 카메라(`160×120`, `fovy=58°`, 실측 깊이 노이즈·드롭아웃 포함)를 장착하고, 사전 파지·파지 중·배치 후 3단계와 로봇 양팔 자가 가림(Self-Occlusion)까지 포함한 독립 분할 데이터셋(`Train 400 / Val 60 / Held-Out Test 80`, 시드 완전 분리)에서 경량 Depthwise-Separable 4채널 RGB-D UNet(`TinyRGBDUNet`)을 학습해 ONNX FP32(`102.0 KB`) 및 Static QDQ INT8(`56.4 KB`, -44.7%)로 변환했다([results/lab04/perception_eval.json](results/lab04/perception_eval.json)).

| 파이프라인 (Held-Out Test `n=80`: 비블랙아웃 77 + 블랙아웃 3) | Segmentation mIoU (가림 구간) | 3D 위치 오차 (mm) | Yaw MAE (°) | ADD-S (mm) | 모델 크기 / 추론 지연 (CPU) |
|---|---:|---:|---:|---:|---|
| `color_centroid_baseline` (색상 임계값 + 원시 중심점) | 0.17% (0.00%) | 274.25 mm | 9.66° | 192.96 mm | — |
| ONNX 마스크 + 원시 깊이 중심점 (Ablation) | 95.74% (95.14%) | **73.35 mm** (시점 편향) | — | — | — |
| **ONNX FP32 + 6D 표면 피팅** (`tote_rgbd_seg_fp32.onnx`) | **95.74% (95.14%)** | **3.61 mm** (중앙값 3.38) | **0.17°** | **3.70 mm** | `102.0 KB` · 1T `4.55 ms` / **4T `2.65 ms (377 FPS)`** |
| **ONNX INT8 QDQ + 6D 표면 피팅** (`tote_rgbd_seg_int8.onnx`) | **95.63% (94.97%)** | **3.59 mm** (중앙값 3.38) | **0.17°** | **3.66 mm** | **`56.4 KB` (-44.7%)** · 1T `6.91 ms` / 4T `3.97 ms (252 FPS)` |

- **시점 편향(Viewpoint Centroid Bias) 20.3배 저감**: 상부 헤드 카메라에서는 토트박스의 상면과 전면만 관측돼 원시 깊이 점군 중심점이 `73.35 mm` 편향되나, 알려진 박스 기하 모델에 대한 3D 부호거리 표면 피팅(`fit_box_6d_pose_from_points`)으로 평균 오차를 **`3.61 mm`**, 회전 오차를 **`0.17°`**까지 줄였다.
- **CPU 추론 가속 및 양자화 트레이드오프**: 단일 스레드 기준 PyTorch FP32(`10.39 ms`, `96.2 FPS`) 대비 ONNX Runtime FP32는 **`4.55 ms` (`219.9 FPS`, 2.28배 가속)**, 4스레드에서는 **`2.65 ms` (`377.1 FPS`, 3.92배 가속)**를 기록했다. Static QDQ INT8은 mIoU 손실 `-0.11%p`로 모델 크기를 `44.7%` 줄였으나, 102 KB급 소형 Depthwise Conv에서는 x86 CPU의 Q/DQ 오버헤드로 인해 FP32가 더 낮은 지연을 보였다.

![Lab 04 Perception, 6D Pose and Latency](results/lab04/perception_6dpose_and_latency.png)

### 2. Paired CRN T0–T4 Pick-and-Place & Manipulation-Aware Vision (30 Pairs / Controller)

`±22°` 회전 토트박스를 인식해 양팔 7-DoF DLS IK로 집어 목표 배치 구역(`(0.50, 0.00)`, `yaw=0°`)에 정렬·배치하고, 배치 후 카메라 검증과 T4 결함(`camera_blackout`, `grasp_slip`) 탐지를 수행한 결과([results/lab04/comparisons.json](results/lab04/comparisons.json)):

| Controller | T0 (Nominal) | T1 (Yaw ±22°) | T2 (DR+Clutter) | T3 (Occluded) | T4 (Faults) | Total | T0–T3 배치 오차 (mm / Yaw) | Exact McNemar (`vs v0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v0_color_openloop` | 6/6 | 6/6 | 3/6 | 4/6 | 1/6 | **20/30 (66.7%)** | `45.0±50.5 mm` / `11.7°` | Baseline |
| `v1_onnx_pose_single_shot` | 6/6 | 6/6 | 6/6 | 6/6 | 3/6 | **27/30 (90.0%)** | `17.5±12.7 mm` / `3.7°` | **`BETTER`** (`p = 0.00781`) |
| `v2_visual_servoing_aware` | 6/6 | 6/6 | 6/6 | 6/6 | 5/6 | **29/30 (96.7%)** | **`17.3±12.6 mm` / `3.7°`** | **`BETTER`** (`p = 0.00195`, 안전 위반 0건) |

![Lab 04 Pick-and-Place Gauntlet](results/lab04/gauntlet_pick_and_place.png)

- Before/After 비교 영상 (`T3 ep 0` 부분 가림·비청색 토트박스, `v0` 바닥 타일 오탐·Yaw `26.9°` 실패 vs `v2` ONNX RGB-D 세그멘테이션 + 6D Pose Pick-and-Place `Yaw 0.8°` 검증 통과): [results/lab04/comparison_ffw_perception_before_after.mp4](results/lab04/comparison_ffw_perception_before_after.mp4) (스냅샷: [results/lab04/video_frame_preview.png](results/lab04/video_frame_preview.png))

---

## 빠른 재현 (Quickstart)

```bash
# 1. 가상환경 동기화 (Python 3.12+)
uv sync --python 3.12 --extra dev

# 2. 공식 ROBOTIS MuJoCo 에셋 내려받기 (third_party/)
uv run python scripts/fetch_robotis_assets.py

# 3. 전체 단위·통합 테스트 실행 (Lab 01 + Lab 02 + Lab 03 + Lab 04, 20 passed)
uv run pytest -v

# 4. Lab 01–04 전체 벤치마크
uv run sim2real-lab01 --episodes-per-tier 6 --seed 42 --demo-episode 0 --output-dir results/lab01
uv run sim2real-lab02 --seed 42 --output-dir results/lab02
MUJOCO_GL=egl uv run sim2real-lab03 --episodes-per-case 6 --seed 42 --output-dir results/lab03
uv run sim2real-lab04 --episodes-per-tier 6 --seed 42 --output-dir results/lab04

# (선택) Lab 04 TinyRGBDUNet 재학습 및 FP32/INT8 ONNX 재변환
uv sync --python 3.12 --extra dev --extra train
uv run python -m lab04_perception_manipulation.model_train --output-dir results/lab04
```

---

## 알려진 한계 (Honest Limitations)

1. **검증 범위 (시뮬레이션 선행 검증)**: 현재 검증 범위는 MuJoCo 강체 시뮬레이션 및 합성 RGB-D 렌더링(외란 건틀릿·접촉 솔버 민감도·ONNX CPU 벤치마크)까지이며 실물 ROBOTIS AI Worker 하드웨어 전이 검증은 미수행 상태다. 실물 투입 전 시뮬레이터 단계에서 구동기 지연·마찰·솔버·자가 가림 퍼셉션 갭을 먼저 제거하는 데 초점을 맞췄다.
2. **모바일 베이스 고정**: Lab 01과 Lab 04에서는 양팔 제어·퍼셉션 검증에 집중하기 위해 `base_link` 자유 관절을 고정했다. 휠-토르소-양팔 전신 협조는 후속 확장에서 다룬다.
3. **Lab 04 인식 범위 및 T4 잔여 실패**: Lab 04는 알려진 단일 기하 규격(산업용 토트박스)에 대한 4채널 RGB-D 세그멘테이션 + 3D 표면 피팅을 검증했으며, 미지 형상(Category-level / Zero-shot) 물체 및 실물 RealSense 광학 아티팩트는 후속 과제다. T4 `grasp_slip` 1건(`ep 2`)은 마찰 저하 시 그리퍼 구조가 박스를 일부 지지해 완전 낙하가 일어나지 않아 미탐으로 기록됐다(`29/30`).

자세한 실패 진단 과정(구동기 지연 20–40 ms에 의한 리밋 사이클 발진 진단 및 해결)과 LinkedIn 게시용 요약은 [EXPERIMENTS.md](EXPERIMENTS.md)에 기록했다.
