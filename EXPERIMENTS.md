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
