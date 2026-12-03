# Sim-to-Real Experiment & Failure Diagnosis Log

## Lab 01 — ROBOTIS AI Worker (`FFW-SG2`) Bimanual Off-Center CoM Transport

### 1. Asset & Scene Composition
- 공식 `ROBOTIS-GIT/robotis_mujoco_menagerie`의 `robotis_ffw/scene_ffw_sg2.xml`을 수정하지 않고 `mujoco.MjSpec.from_file()`로 동적 합성했다.
- 작업대(`z = 0.80 m`), 양팔 고마찰 패드(`condim=4`), 내부 이동식 편심 밸러스트를 가진 토트박스를 부착하고 프리플라이트(정지 안정성, 음/양성 목표 판정)를 통과시켰다([results/lab01/preflight.json](results/lab01/preflight.json)).

### 2. 핵심 디버깅 이력

#### Iteration 1 — 7-DoF 양팔 중력 처짐 보상 & 서브트리 접촉력 집계
- **증상**: 초기 `T0` 테스트에서 박스가 `z = 0.935 m`(+5.5 cm)까지만 들리고 `peak_contact_force_n = 0.0 N`으로 기록됨.
- **원인**:
  1. 7-DoF 팔 자체 질량 + 2.4 kg 토트 하중으로 인해 `kp=600` 포지션 제어에서 ~6–7 cm 정상상태 중력 처짐 발생.
  2. `FFW-SG2` 원본 그리퍼 메시(`gripper_l_*`, `gripper_r_*`)가 부착 패드보다 먼저 토트와 접촉해 단일 패드 geom ID 조회에서 접촉력이 누락됨.
- **수정**: 리프트 목표 높이를 중력 처짐만큼 보정(`+0.25 m`)하고, `arm_{l,r}_link7` 및 `gripper_{l,r}_*` 바디 서브트리 전체 collision geom의 3D 접촉력을 합산하도록 변경.

#### Iteration 2 — 구동기 지연(20–40 ms)에 의한 폐루프 리밋 사이클 발진 진단
- **증상**: 첫 90에피소드 벤치마크에서 `v1_load_balanced`가 `T1–T3`에서 `1/6` 성공에 그치며 `WORSE` 판정을 받았다.
- **텔레메트리 원인 분석**:
  - `bimanual_diagnostics.png`의 롤 궤적에서 `t = 3.5..5.2 s` 구간에 `±5° → ±9°`로 증폭되는 전형적인 **지연 유발 리밋 사이클 발진(Delay-Induced Limit Cycle Oscillation)**이 관측됐다.
  - 원인 ①: 리프트 중에도 박스 수평 좌표(`bx, by`)를 계속 추종해 좌우 패드가 박스 진동을 따라 흔들림.
  - 원인 ②: 20–40 ms 구동기 지연이 존재하는 상태에서 고이득 PI 롤 보정(`0.32 * roll + 0.45 * roll_int`)이 위상 여유를 잠식.
- **수정**:
  1. `squeeze` 종료 직전(`t = 1.85 s`) 수평 파지 앵커(`bx, by`)를 고정하고 리프트 중에는 Z와 롤만 피드백.
  2. 롤 측정값에 저역통과 필터(`alpha=0.15`)를 적용하고 적분항을 제거한 감쇠 비례 보정(`0.085 * roll_filt`, `±22 mm` 클램프)으로 전환.
- **재검증 결과**:
  - `v0_symmetric`: **17/30 (56.7%)** (`T2` 0/6, 최대 롤 22.3°, 접촉력 최대 236.2 N)
  - `v1_load_balanced`: **27/30 (90.0%)** (`T2` 6/6, `T3` 6/6, 최대 롤 2.0°/3.9°, 안전 위반 0건, Exact McNemar `p = 0.00098`)
  - `v2_fault_aware`: **30/30 (100.0%)** (`T4` `vision_freeze`/`arm_l_stall` 3/3 정확 탐지, 오경보 0건, Exact McNemar `p = 0.00012`, 판정 **`BETTER`**)

### 3. Sim-to-Real 물리 솔버 민감도 발견
- OAT 민감도 스윕([results/lab01/sensitivity.json](results/lab01/sensitivity.json))에서 MuJoCo 기본 솔버(`cone=pyramidal, impratio=1, noslip=0`)로 전환했을 때, 동일한 `v0_symmetric` 제어기와 물리 모델인데도 롤 기울기가 `5.25°`까지 커지며 리프트 유지에 실패했다.
- 시뮬레이션에서 검증 통과한 제어기가 실물이나 고정밀 솔버에서 깨지는 대표적인 **Solver Fidelity Gap**을 수치로 확인한 사례다.

### 4. LinkedIn 공유용 요약 초안

> ROBOTIS 공식 오픈소스 세미 휴머노이드 **AI Worker (FFW-SG2)**의 MuJoCo 모델을 기반으로, **편심 무게중심(Off-Center CoM) 토트박스 양팔 협조 이송** Sim-to-Real 벤치마크(Lab 01)를 구축했습니다.
>
> - **환경**: `ROBOTIS-GIT/robotis_mujoco_menagerie`의 `ffw_sg2.xml`을 `MjSpec`으로 합성해 편심 밸러스트 박스, 20–40 ms 구동기 지연 링 버퍼, T0–T4 Paired CRN 외란 건틀릿 구성
> - **핵심 디버깅**: 첫 폐루프 제어기(`v1`)가 20–40 ms 구동기 지연 하에서 고이득 PI 롤 보정으로 리밋 사이클 발진(`±9°`)을 일으키며 낙하 → 수평 앵커 고정 + LPF 기반 지연 안정화 보정으로 해결
> - **정량 결과 (5개 외란 티어 × 6에피소드 = 30쌍 Paired CRN)**:
>   - `v0_symmetric`: 17/30 (T2 0/6, 최대 롤 22.3°, 접촉력 236.2 N 위반)
>   - `v1_load_balanced`: 27/30 (T2·T3 12/12, 최대 롤 3.9°, 안전 위반 0건, Exact McNemar `p = 0.00098`)
>   - `v2_fault_aware`: **30/30** (T4 `vision_freeze`/`arm_l_stall` 3/3 탐지, 오경보 0건, `p = 0.00012`)
> - **솔버 민감도 발견**: 5축 OAT 스윕에서 MuJoCo 접촉 솔버(`pyramidal, impratio=1` vs `elliptic, impratio=5, noslip=3`)가 단일 요인 중 가장 먼저 리프트 실패를 유발함을 확인
> - **검증 범위**: 현재 검증 범위는 MuJoCo 시뮬레이션(외란 건틀릿·접촉 솔버 민감도)까지이며 실물 전이 검증은 미수행 상태입니다. 실물 투입 전 시뮬레이터 단계에서 구동기 지연·마찰·솔버 갭을 먼저 제거하는 데 초점을 맞췄습니다.
>
> 다음 편(Lab 02)에서는 ROBOTIS **AI SAPIENS (K1 rev2)** 이족 휴머노이드의 Push-Recovery 생존 영역(Viability Map)과 DYNAMIXEL-Q 토크·열부하($\int \tau^2 dt$) 분석을 이어갑니다.

---

## Lab 02 — ROBOTIS AI SAPIENS (`K1 rev2`) Push-Recovery Viability Kernel & Thermal Load

### 1. 물리 모델 & 1원칙 디버깅 이력
- **공식 스펙 반영**: `third_party/ai_sapiens/ai_sapiens_description/mujoco/k1_rev2/scene.xml` (총 질량 `37.55 kg`, 23 DoF, `QC080-240-R020-RE` ±96.864 N·m / `QC060-200-R020-RE` ±47.277 N·m).
- **도립진자 임계 강성 진단**: 초기 `ankle_pitch kp = 80 N·m/rad`에서 무외력 전도 발생 → 37.55 kg K1의 발목당 도립진자 임계 강성 $mgh/2 \approx 127\text{ N}\cdot\text{m/rad}$ 미만임을 확인하고 `kp = 180, kd = 15`로 보정해 정지 안정화.
- **관절 축 부호 검증**: `k1.xml`의 `ankle_pitch`(+Y, parent=shin, child=foot)는 양(+) 토크가 발끝을 눌러 CoM을 뒤로 밀고, `hip_pitch`는 양(+) 방향이 상체를 직립시키는 구조임을 텔레메트리로 검증.

### 2. 정량 결과 (6×5 Paired Grid = 30 Pairs + 0–24 ms Latency Sweep)
- `v0_pd_fixed`: **10/30 (33.3%)** (6 N·s까지 생존)
- `v1_dcm_balance` (Capture Point / DCM $\xi = x + \dot{x}/\omega_n$ + 발목 CoP/고관절/팔 모멘텀): **20/30 (66.7%)** (10 N·s까지 생존, 6 N·s 피치 `7° → 1°` 저감, `n01=10, n10=0`, Exact McNemar `p = 0.00098 < 0.025`, 판정 **`BETTER`**, 안전 회귀 없음)
- **구동기 지연 절벽 (`J = 10 N·s, μ = 0.65`)**: `0–4 ms`에서는 피치 `6–7°`로 안정 복구하나 **`24 ms`**에서 위상 지연으로 피치가 `41.1°`까지 급등하며 붕괴.
- **DYNAMIXEL-Q 열부하 집중**: 발목 전략 복구 시 열부하 프록시($\int \tau^2 dt$)가 `ankle_pitch`와 `knee`에 집중되는 하드웨어 병목 확인.
- **마찰 열 불변 원인 진단 (Lab 03 연계)**: Lab 02 격자에서 마찰 열 변화가 없던 원인이 MuJoCo 기본 `max()` 마찰 결합 규칙(발바닥 `μ = 1.0` 마스킹) 때문이었음을 확인했고, 이를 Lab 03의 `apply_k1_true_friction()`으로 진단·수정했다.

### 3. LinkedIn 공유용 요약 초안 (Lab 02 — Lab 01 게시 후 3~5일 간격 추천)

> Sim-to-Real 갭 분석 시리즈 두 번째 실험(Lab 02)으로, ROBOTIS 공식 오픈소스 이족 휴머노이드 **AI SAPIENS (K1 rev2, 37.55 kg, 23 DoF)**의 **Push-Recovery 생존 영역(Viability Map)과 구동기 지연·열부하 분석**을 진행했습니다.
>
> - **제어기 비교**: 고정 PD(`v0_pd_fixed`) vs Capture Point / DCM($\xi = x + \dot{x}/\omega_n$) 기반 발목-고관절-팔 모멘텀 제어(`v1_dcm_balance`)
> - **6×5 생존 영역 격자 (충격량 4–14 N·s × 마찰 0.35–1.00, 30쌍 Paired CRN)**:
>   - `v0_pd_fixed`: **10/30 (33.3%)** (6 N·s 한계)
>   - `v1_dcm_balance`: **20/30 (66.7%)** (10 N·s까지 복구, 생존 영역 2배 확장, Exact McNemar `p = 0.00098`)
> - **Sim-to-Real 핵심 병목 2가지**:
>   1. **구동기 지연 절벽**: 0–4 ms에서는 피치 6–7°로 안정 복구하지만, **24 ms 지연**에서 위상 지연으로 피치가 41.1°까지 급등하며 붕괴
>   2. **DYNAMIXEL-Q 열부하($\int \tau^2 dt$) 편중**: 비보행 발목 전략 복구 시 열부하가 `ankle_pitch`와 `knee`에 집중됨을 정량 확인
> - **검증 범위**: 현재 검증 범위는 MuJoCo 강체 시뮬레이션(생존 영역·구동기 지연·열부하 프록시 분석)까지이며 실물 전이 검증은 미수행 상태입니다. 실물 투입 전 제어 지연 한계와 구동기 부하 병목을 먼저 수치화하는 데 초점을 맞췄습니다.

---

## Lab 03 — Cross-Platform Physics Fidelity / SysID & 공식 ROBOTIS K1 ONNX RL vs 모델 기반 제어기 비교

### 1. 실행 환경 및 에셋 검증
- **하드웨어**: Intel Core Ultra 9 185H (16C/22T), 30 GiB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM, CUDA 13.2), Ubuntu 24.04.5 LTS, Python 3.12.3, `uv 0.13.9`, `mujoco 4.1.0`, `onnxruntime 1.32.0`.
- **공식 ONNX 정책 스펙 1:1 정합**: `third_party/ai_sapiens/ai_sapiens_sim2real/assets/k1/locomotion/velocity/walk_default/params/sim2real.yaml`과 C++ 소스(`observation_manager.cpp`, `observations.cpp`, `action_pipeline.cpp`, `shared_control_data.hpp`)를 직접 대조해 다음 규격을 추측 없이 구현했다.
  - 입력 `obs` (`[1, 390]`): `use_gym_history=false` (term-major, 각 항 oldest→newest 5프레임) — `base_ang_vel` (`×0.2`), `projected_gravity` (`q.conjugate() * [0, 0, -1]`), `velocity_commands` (`[0,0,0]`), `joint_pos_rel`, `joint_vel_rel` (`×0.05`), `last_action`.
  - 출력 `actions` (`[1, 23]`): `q_target = raw_action * 0.25 + default_position`, `step_dt = 0.02 s` (50 Hz) + 250 Hz 로컬 PD 서보.

### 2. 핵심 디버깅 & Sim-to-Real 함정 발견 이력

#### Finding 1 — MuJoCo `max(geom1, geom2)` 마찰 결합 함정 발견 및 수정
- **증상**: 초기 K1 마찰 스윕에서 `floor` geom의 마찰을 `0.20`까지 낮춰도 `tilt`와 열부하가 `μ = 0.65`와 소수점까지 완전히 동일하게 나오는 현상 발견.
- **원인**: MuJoCo는 두 geom의 `priority`가 모두 `0`일 때 접촉 마찰을 **`max(geom1.friction, geom2.friction)`**으로 계산한다. `k1_rev2`의 양 발바닥 충돌 geom(`left/right_ankle_roll_link_collision_0`) 마찰이 `1.0`으로 고정되어 있어 `floor`만 `0.20`으로 낮춰도 유효 마찰이 `1.0`으로 마스킹되었다.
- **수정**: Lab 03에서는 `apply_k1_true_friction()`으로 `floor`와 양 발바닥 충돌 geom을 동시에 스케일링해 실제 저마찰 슬립(`μ = 0.15`에서 ONNX RL도 3/6 전도)을 정확히 재현했다. (기존 Lab 02 코드와 결과는 하위 호환을 위해 유지.)

#### Finding 2 — 토크 버스 지연 vs 로컬 온보드 PD 위치 명령 지연의 극적 차이
- **관측 (`J = 10 N·s, μ = 0.65`)**:
  - `rl_walk_onnx`의 PD 출력 **토크(`tau`) 자체에 버스 지연**을 주입하면 저감쇠 게인(`kp=100–200, kd=2–5`)이 위상 지연과 공진해 불과 **`8 ms`**에서 붕괴하며 열부하가 `2,417 → 29,419 N²·m²·s`로 **12.2배 폭증**했다.
  - 반면 실제 ROBOTIS DYNAMIXEL-Q 배포 구조처럼 상위 50 Hz RL 정책의 **위치 목표(`q_target`)에만 통신 지연**을 두고 로컬 온보드 PD 서보가 즉각 반응하도록 분리하면 **`80 ms`** 지연까지 안정 복구하고 **`100 ms`**에서야 붕괴했다.
- **시사점**: 상위 판단(50 Hz RL 정책)과 빠른 로컬 실행기(온보드 PD 서보)의 시간 척도 분리가 Sim-to-Real 지연 내성을 10배 이상 확장함을 정량 입증했다.

#### Finding 3 — Cross-Platform 8축 SysID에서 접촉 솔버 콘(`cone`)이 공통 1위 지배 요인
- `FFW-SG2`와 `K1 rev2` 두 플랫폼 모두에서 단일 요인 중 생존률을 동시에 `-50%p` 떨어뜨린 것은 **`cone=elliptic → pyramidal`** (`impact=0.527`: FFW `6/6 → 3/6`, K1 `4/6 → 1/6`)이었다.
- 물리 갭 중에서는 **질량/관성 오차(`±15%`, `0.348`)**, **구동기 Kp/Kd 드리프트(`0.7–1.2x`, `0.341`)**, **구동기 지연(`0–30 ms`, `0.335`)** 순으로 지배적이었다.

### 3. 정량 요약 & 실패 분류표 (K1 ONNX RL vs DCM, 30 Paired CRN)
- `v1_dcm_balance`: **9/30 (30.0%)** — `ok: 9`, `fall_pelvis_drop: 21` (비보행 발목 전략 한계 `10 N·s`)
- `rl_walk_onnx`: **27/30 (90.0%)** — `ok: 27`, `fall_pelvis_drop: 3` (모두 `μ = 0.15` 빙판 수준 마찰에서만 실패)
- **통계 판정**: `n01 = 18, n10 = 0`, 단측 Exact McNemar `p = 3.81e-06 < 0.025`, `safety_regression = false` → **`BETTER`**
- **열부하 절감**: 공통 생존 9쌍 평균 $\int \tau^2 dt$가 `27,624.8 → 1,862.8 N²·m²·s` (**14.8배 절감**). `J = 10 N·s, μ = 0.65`에서는 `64,258 → 2,417` (**26.6배 절감**).

### 4. LinkedIn 공유용 요약 초안 (Lab 03)

> ROBOTIS 오픈소스 휴머노이드 Sim-to-Real 연구 시리즈 세 번째 실험(**Lab 03**)으로, **AI Worker (`FFW-SG2`) + AI SAPIENS (`K1 rev2`) 통합 8축 SysID 민감도 분석**과 **공식 ROBOTIS `policy.onnx` RL 정책 vs 모델 기반 DCM 제어기** 비교를 완료했습니다.
>
> **1. 두 휴머노이드에서 가장 먼저 제어기를 무너뜨리는 갭은 무엇인가? (8축 Cross-Platform Tornado)**
> - 접촉 솔버 4축(`cone`, `impratio`, `noslip`, `timestep`)과 물리 갭 4축(지연 `0–30 ms`, 마찰 `0.4–1.2x`, 질량/관성 `±15%`, Kp/Kd 드리프트 `0.7–1.2x`)을 Paired CRN으로 스윕한 결과, **MuJoCo 접촉 솔버 콘(`elliptic` → `pyramidal`)**이 두 플랫폼 생존률을 동시에 `-50%p` 떨어뜨린 1위 지배 요인이었습니다(FFW `6/6→3/6`, K1 `4/6→1/6`).
> - 물리 갭 중에서는 질량/관성 오차(`±15%`), 구동기 게인 드리프트(`0.7–1.2x`), 구동기 지연(`0–30 ms`) 순으로 민감도가 높았습니다.
>
> **2. 공식 ROBOTIS K1 `walk_default` ONNX RL 정책 vs 모델 기반 DCM 제어기 (30쌍 Paired CRN)**
> - `sim2real.yaml`과 C++ `ObservationManager` 소스를 1:1 대조해 비특권 관측(`390-dim`, 5프레임 히스토리)으로 추론한 결과, `6–28 N·s` × `μ = 0.15–0.90` 격자에서 **DCM 9/30 (30.0%) vs ONNX RL 27/30 (90.0%)** (`Exact McNemar p = 3.81e-06`, 안전 회귀 0건).
> - 동적 보행 스텝으로 운동량을 소산하는 ONNX RL은 공통 생존 조건에서 DYNAMIXEL-Q 열부하($\int \tau^2 dt$)를 **평균 14.8배(`27,625 → 1,863`)** 낮췄습니다.
> - **제어 아키텍처 발견**: RL 출력 토크 버스에 지연을 넣으면 `8 ms`에서 붕괴하지만, 실물 DYNAMIXEL-Q처럼 로컬 온보드 PD 서보 앞단(`q_target`)에만 통신 지연을 두면 **`80 ms`**까지 안정 복구했습니다. 상위 정책과 로컬 서보의 시간 척도 분리가 실전 지연 내성의 핵심임을 수치로 확인했습니다.
>
> **검증 범위**: 현재 검증 범위는 MuJoCo 시뮬레이션까지이며 실물 전이 검증은 미수행 상태입니다. 실물 투입 전 시뮬레이터 단계에서 솔버·지연·물리 갭을 먼저 수치화하는 데 초점을 맞췄습니다.


---

## Lab 04 — ROBOTIS AI Worker (`FFW-SG2`) RGB-D Perception-to-Manipulation 폐루프 검증

### 1. 핵심 디버깅 & Sim-to-Real 퍼셉션 함정 발견 이력

#### Finding 1 — 상부 헤드 카메라 시점 편향(Viewpoint Centroid Bias) 73.35 mm 규명 및 20.3배 저감
- **현상**: `head_rgbd` 카메라에서 토트박스의 상면과 전면만 관측되므로, 세그멘테이션된 3D 깊이 점군의 중앙값(Raw Depth Centroid)을 그대로 쓰면 실제 박스 중심 대비 평균 **`73.35 mm`**의 체계적 편향이 발생한다.
- **조치**: 상면 2D PCA로 초기 Yaw와 중심을 잡은 뒤, 알려진 박스 기하에 대한 3D 부호거리 표면 잔차(`soft_l1` 비선형 최소제곱)로 6D Pose를 피팅해 Held-Out Test(`n=80`) 평균 위치 오차를 **`3.61 mm`**(중앙값 `3.38 mm`), Yaw MAE를 **`0.17°`**, ADD-S를 **`3.70 mm`**로 20.3배 줄였다.

#### Finding 2 — 휴머노이드 양팔 자가 가림(Arm-in-FOV Self-Occlusion) 분포 이동 해결
- **현상**: 초기 학습 데이터에서 로봇 팔을 대기 자세로 고정했더니, 실제 폐루프 실행 `t = 0.00 s`에서는 `IoU = 0.987 / 오차 3.1 mm`였으나 `t = 0.20 s`에 로봇 양팔이 `head_rgbd` 시야에 진입하자 근거리 팔 링크를 전경으로 오탐하며 `IoU = 0.000`으로 붕괴했다.
- **조치**: ① 학습·검증·테스트 데이터 생성 시 양팔 14-DoF 접근·파지 자세를 IK로 랜덤화해 자가 가림을 명시적으로 증강하고, ② 추론 단에서 3D 작업공간 ROI 검증(`_select_workspace_component`)과 실제 센서 블랙아웃 판별(유효 깊이 비율 `< 5%` 또는 RGB 분산 `< 1.0`)을 분리해 전 구간 안정 추적을 확보했다.

#### Finding 3 — 6-DoF 강성 회전 IK vs 위치 기반 양팔 접촉 쌍 정렬
- **현상**: 7-DoF 팔에 강한 손목 회전 제약(`0.14 * jacr`)을 동시에 걸자 좌측 팔이 작업공간 안쪽으로 수렴하지 못해 접촉력이 `36–50 N`에 그치며 리프트에 실패했다.
- **조치**: 회전된 박스 양측면 법선(`±side_dir(yaw)`)을 따라 양팔 TCP 목표 쌍을 배치하고 낮은 널스페이스 바이어스(`0.05`)의 6회 반복 DLS IK로 전환해 `±22°` 초기 회전 토트를 안정 파지·정렬(`yaw 3.7°`, 배치 오차 `17.3±12.6 mm`)하도록 개선했다.

### 2. 정량 결과 요약 (Held-Out Test `n=80` + Paired CRN 30쌍)
- **세그멘테이션 & 6D Pose**: ONNX FP32 `mIoU 95.74%`(가림 `95.14%`), `3.61 mm / 0.17° / ADD-S 3.70 mm` vs 색상 기준선 `mIoU 0.17% / 274.25 mm`.
- **ONNX 추론 최적화**: PyTorch FP32(1T) `10.39 ms (96.2 FPS)` → ORT FP32(1T) `4.55 ms (219.9 FPS)` → ORT FP32(4T) **`2.65 ms (377.1 FPS)`**; Static QDQ INT8은 모델 크기 `102.0 → 56.4 KB`(-44.7%, mIoU `95.63%`, `-0.11%p`).
- **Paired CRN Pick-and-Place (30쌍)**: `v0_color_openloop` `20/30(66.7%)` → `v1_onnx_pose_single_shot` `27/30(90.0%, p=0.00781)` → `v2_visual_servoing_aware` **`29/30(96.7%, p=0.00195, 안전 위반 0건)`**. T4 `grasp_slip` 1건(`ep 2`)은 그리퍼 기구 지지 때문에 완전 낙하가 발생하지 않아 미탐으로 정직 기록.
