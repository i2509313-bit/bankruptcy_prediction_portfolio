# bankruptcy_prediction_portfolio
# 기업 부도위험 예측 모델링 (Elastic Net 제약 하 전처리·피처 엔지니어링 최적화)

> **고정된 선형 모델(Elastic Net 로지스틱 회귀)과 0.5 분류 임계값 제약 속에서**, 데이터 누수(Data Leakage) 없는 커스텀 전처리 파이프라인과 비선형 교호작용 설계만으로 극심한 불균형 데이터(파산율 3.23%)의 MCC 성능을 개선한 프로젝트입니다.

- **최종 성과:** 참여자 35명 중 종합 **13위** (합산 172점 / Train 13위 `0.6206`, Test 17위 `0.4042`)
- **검증 신뢰도:** 5-Fold OOF MCC **`0.4075`** ≈ 실제 Test MCC **`0.4042`** (다중 시드 평균 **`0.4075 ± 0.0155`**)

---

## 1. 문제 정의 및 제약 조건

- **데이터 규모:** Train 5,114건 (정상 4,949건 / 파산 165건, **3.23%**), Test 1,705건, 재무 지표 95개
- **EDA로 확인한 핵심 이슈:**
  1. **극심한 클래스 불균형:** 파산 비율 3.23%로 기본 0.5 임계값에서 재현율(Recall) 급락 (`0.1636`)
  2. **거대 스케일 이상치:** 대다수 변수가 0~1 범위이나, 일부 변수에 $10^9 \sim 10^{10}$ 단위 극단값 혼재
  3. **결측치 및 중복/상수 열:** 15개 주요 변수 약 5% 결측, 상수 열(`Net Income Flag`) 및 완전 중복 열 2개 존재
- **고정 제약 조건:**
  - 모델: `LogisticRegression(penalty='elasticnet', l1_ratio=0.5, C=1, solver='saga', max_iter=10000, random_state=261031)`
  - 분류 기준선(Threshold): **0.50 고정**
  - 평가 지표: **MCC (Matthews Correlation Coefficient)**

---

## 2. 데이터 누수 방지 파이프라인 설계

모든 통계량과 변수 선택 규칙은 **오직 학습(Train) 폴드에서만 `fit`**되도록 `scikit-learn` 호환 커스텀 변환기(`src/transformers.py`)로 구현했습니다. 또한 리샘플링은 검증·테스트 데이터 오염을 원천 차단하기 위해 **파이프라인 외부**에서 학습 직전에만 적용했습니다.

1. `ColumnDropper`: 상수 열(`Net Income Flag`) 및 완전 중복 열 2개 제거
2. `SelectiveLogTransformer`: Train 기준 최댓값 > 1.0인 거대 이상치 변수만 자동 선별해 `clip` + `log1p` 1차 압축
3. `SimpleImputer(strategy='median')`: 이상치 영향을 받지 않는 중앙값 대체
4. `QuantileTransformer(output_distribution='normal')`: 양극화·편향된 재무 지표 분포를 정규분포로 변환
5. `TopKInteractionTransformer(top_k=24)`: Train 상관계수 상위 24개 변수의 2차 교호작용·제곱항 300개 생성 (최종 입력 392개)
6. `StandardScaler`: 교호작용 항 생성 후 달라진 스케일을 Elastic Net 규제 조건에 맞게 표준화
7. `oversample_minority(target_ratio=0.12)`: 학습 데이터에만 순수 NumPy 복원 추출 적용 (파산 165건 → 674건, 전체 5,623건)

![Distribution Transformation](assets/distribution_transform.png)
*▲ 거대 이상치 변수(`Operating Expense Rate`)가 `log1p` 1차 압축 후에도 양극화되어 있었으나, `QuantileTransformer`를 거쳐 대칭 정규분포로 변환된 모습*

---

## 3. 실험 결과 (5-Fold Stratified OOF Ablation Study)

### 3-1. 단계별 성능 변화
각 전처리 모듈을 순차적으로 추가하며 5-Fold OOF 성능을 측정했습니다.

| 실험 단계 | OOF MCC | Precision | Recall | F1 | PR-AUC | 핵심 변화 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** (Imputer + Scaler) | `0.2356` | `0.3857` | `0.1636` | `0.2298` | `0.2751` | 불균형으로 인한 재현율 저하 |
| **Step 1** (+ Drop/Log + Oversample 12%) | `0.3919` | `0.3628` | `0.4727` | `0.4105` | `0.2919` | MCC `+0.1563` 대폭 상승 |
| **Step 2** (+ Quantile Normal) | `0.4069` | `0.3621` | `0.5091` | `0.4232` | `0.3695` | PR-AUC `+0.0776` 판별력 도약 |
| **Final** (+ TopK=24 Interaction) | **`0.4075`** | **`0.3710`** | `0.4970` | **`0.4249`** | `0.3683` | Precision 소폭 개선 및 최종 확정 |

![Ablation OOF MCC](assets/ablation_oof_mcc.png)

### 3-2. 혼동행렬, PR Curve 및 일반화 성과
- **OOF 혼동행렬:** 실제 파산 165건 중 **82건(49.7%)** 포착 (TN 4,810 / FP 139 / FN 83 / TP 82), PR-AUC **`0.275` → `0.368`** 개선
- **Test 분포 점검:** Test 1,705건 중 63건(**3.70%**)을 파산으로 예측해 원본 파산율(3.23%)과 유사한 균형 유지
- **과적합 방어:** 리더보드에서 Train 1·2위(`0.9650`, `0.9372`)가 Test 22·29위(`0.3772`, `0.3419`)로 급락한 반면, OOF 검증 기준으로 모델 복잡도를 통제해 Train 13위(`0.6206`) / Test 17위(`0.4042`)의 안정적인 균형을 달성했습니다.

![OOF Confusion Matrix and PR Curve](assets/oof_cm_pr_curve.png)

---

## 4. 모델 해석 (Elastic Net 회귀 계수)

표준화된 피처에 대한 회귀 계수(`coef_`) 상위·하위 8개 변수를 확인한 결과, **상위 영향 요인의 절반 이상이 `TopKInteractionTransformer`로 생성한 2차 교호작용 항**으로 나타났습니다. 이는 단일 재무 비율보다 수익성·이자보상 지표와 순자산 성장률의 복합 패턴이 부도 판별에 적극 활용되었음을 보여줍니다. *(※ 다중공선성과 분포 변환이 반영된 모델 내부 기여도로 해석)*

![Top Coefficients](assets/top_coefficients.png)

---

## 5. 확장 검증 (수업 제약 밖의 안정성·대안 기법 비교)

### 5-1. 다중 시드 안정성 검증 (5 Seeds)
고정 시드(`261031`) 의존 여부를 확인하기 위해 5개 시드로 5-Fold OOF MCC를 재측정한 결과, 평균 **`0.4075 ± 0.0155`**로 특정 시드에 치우치지 않는 일관된 성능을 확인했습니다.
- `Seed 42`: `0.4038` | `Seed 100`: `0.3863` | `Seed 777`: `0.4347` | `Seed 2026`: `0.4052` | `Seed 261031`: `0.4075`

### 5-2. 임계값 최적화 및 `class_weight='balanced'` 비교

| 불균형 대응 방식 | 고정 임계값 (`0.50`) OOF MCC | 최적 임계값 (Best th) OOF MCC | 해석 |
| :--- | :---: | :---: | :--- |
| **Oversample 12% (최종 채택)** | **`0.4075`** | `0.4174` (`th = 0.49`) | 예측 확률 중심이 `0.50` 부근에 정밀하게 보정됨 |
| `class_weight='balanced'` | `0.3898` | `0.4120` (`th = 0.76`) | 과도한 가중치로 확률이 부풀어 `0.50` 고정 시 오탐 증가 |

---

## 6. 회고 및 개선 방향

- **복잡도 대비 효율 점검:** Ablation Study 결과 `QuantileTransformer` 단계까지가 핵심 성능 향상 구간(`0.2356` → `0.4069`)이었으며, `TopK=24` 교호작용(파생 300개)의 추가 상승폭은 제한적(`+0.0006`)이었습니다. 실무 운영 환경이라면 모델 경량화와 해석력을 위해 Step 2 구성을 우선 고려할 수 있습니다.
- **향후 확장:** 선형 모델 제약을 해제한 환경에서 트리 기반 모델(`LightGBM`, `CatBoost`) 및 `SMOTE` 계열 리샘플링과의 성능·유지보수성 비교를 확장할 계획입니다.

---

## 7. 폴더 구조

```text
├── README.md
├── assets/
│   ├── ablation_oof_mcc.png
│   ├── distribution_transform.png
│   ├── oof_cm_pr_curve.png
│   └── top_coefficients.png
├── src/
│   └── transformers.py                      # 커스텀 전처리 모듈 및 오버샘플링 함수
└── notebooks/
    └── bankruptcy_prediction_portfolio.ipynb # EDA, OOF 검증, 시각화 및 확장 실험
```

> *※ 원본 CSV 데이터(`train.csv`, `test.csv`)는 수업 규정상 저장소에 포함하지 않았습니다.*
