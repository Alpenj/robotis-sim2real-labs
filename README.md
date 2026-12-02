# ROBOTIS Open-Source Humanoid Sim-to-Real Labs (`robotis-sim2real-labs`)

**시뮬레이션 환경과 현실의 갭(Sim-to-Real Gap)을 정량적으로 진단하고 줄이는 연구 시리즈.**  
ROBOTIS 공식 오픈소스 휴머노이드 MuJoCo 모델(`AI Worker FFW-SG2`, `AI SAPIENS K1 rev2`)을 기반으로, 접촉 물리 모델링·외란 건틀릿(Paired CRN)·구동기 지연/열부하·솔버 민감도 분석을 주기적으로 누적한다.

---

## Multi-Lab Roadmap (주기적 연구 시리즈)

| Lab | 플랫폼 (공식 MJCF) | 핵심 Sim-to-Real 주제 | 상태 |
|---|---|---|---|
| **Lab 01** | **ROBOTIS AI Worker (`FFW-SG2`)** | 편심 무게중심(Off-Center CoM) 양팔 협조 이송 + T0–T4 Paired CRN 건틀릿 + 5축 갭 민감도 스윕 | **완료** |
| **Lab 02** | **ROBOTIS AI SAPIENS (`K1 rev2`)** | 이족 휴머노이드 Push-Recovery 생존 영역(Viability Map) + 0–24 ms 구동기 지연 절벽 + DYNAMIXEL-Q 열부하($\int \tau^2 dt$) | **완료** |
| **Lab 03** | **AI Worker + AI SAPIENS 통합** | MuJoCo 접촉 솔버(`cone`/`impratio`/`noslip`)·구동기 지연·관성/마찰 오차 Cross-Platform SysID 민감도 연구 | 예정 |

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

![Lab 02 Viability Map and Latency Cliff](results/lab02/viability_and_latency.png)

![Lab 02 DCM and Thermal Diagnostics](results/lab02/dcm_and_thermal.png)

- Before/After 비교 영상 (`J = 8 N·s, μ = 0.35`, 동일 조건에서 `v0_pd_fixed` 전도 vs `v1_dcm_balance` 복구): [results/lab02/comparison_k1_push_before_after.mp4](results/lab02/comparison_k1_push_before_after.mp4)

---

## 빠른 재현 (Quickstart)

```bash
# 1. 가상환경 동기화 (Python 3.12+)
uv sync --python 3.12 --extra dev

# 2. 공식 ROBOTIS MuJoCo 에셋 내려받기 (third_party/)
uv run python scripts/fetch_robotis_assets.py

# 3. 전체 단위·통합 테스트 실행 (Lab 01 + Lab 02, 7 passed)
uv run pytest -v

# 4. Lab 01 전체 벤치마크 (AI Worker FFW-SG2)
uv run sim2real-lab01 --episodes-per-tier 6 --seed 42 --demo-episode 0 --output-dir results/lab01

# 5. Lab 02 전체 벤치마크 (AI SAPIENS K1 rev2)
uv run sim2real-lab02 --seed 42 --output-dir results/lab02
```

---

## 알려진 한계 (Honest Limitations)

1. **검증 범위 (시뮬레이션 선행 검증)**: 현재 검증 범위는 MuJoCo 강체 시뮬레이션(외란 건틀릿·접촉 솔버 민감도)까지이며 실물 ROBOTIS AI Worker 하드웨어 전이 검증은 미수행 상태다. 실물 투입 전 시뮬레이터 단계에서 구동기 지연·마찰·솔버 갭을 먼저 제거하는 데 초점을 맞췄다.
2. **모바일 베이스 고정**: Lab 01에서는 양팔 편심 하중 제어와 접촉 물리에 집중하기 위해 `base_link` 자유 관절을 고정했다. 휠-토르소-양팔 전신 협조는 후속 확장에서 다룬다.
3. **인식 추상화**: `detected_box_pos` 및 `detected_box_roll_rad`는 RGB-D 픽셀 추론 대신 가우시안 노이즈와 프리즈 결함을 주입한 인터페이스로 모델링했다.

자세한 실패 진단 과정(구동기 지연 20–40 ms에 의한 리밋 사이클 발진 진단 및 해결)과 LinkedIn 게시용 요약은 [EXPERIMENTS.md](EXPERIMENTS.md)에 기록했다.
