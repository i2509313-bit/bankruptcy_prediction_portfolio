"""
기업 부도위험 예측 프로젝트를 위한 데이터 누수 방지 커스텀 전처리 모듈.

- ColumnDropper: 상수 열 및 완전 중복 열 제거
- SelectiveLogTransformer: Train 기준 최댓값 초과 변수 선별 log1p 변환
- TopKInteractionTransformer: Train 상관계수 상위 K개 변수의 2차 교호작용/제곱항 생성
- oversample_minority: 순수 NumPy 기반 학습 전용 소수 클래스 복원 추출
- build_pipeline: 전처리 및 Elastic Net 로지스틱 회귀 파이프라인 생성기
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, QuantileTransformer, StandardScaler

DEFAULT_RANDOM_STATE = 261031

DEFAULT_COLS_TO_DROP = [
    " Net Income Flag",
    " Current Liability to Liability",
    " Current Liability to Equity",
]


class ColumnDropper(BaseEstimator, TransformerMixin):
    """상수 열 및 완전 중복 열 제거 변환기."""

    def __init__(self, cols_to_drop=None):
        self.cols_to_drop = cols_to_drop if cols_to_drop is not None else DEFAULT_COLS_TO_DROP

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=self.cols_to_drop, errors="ignore")


class SelectiveLogTransformer(BaseEstimator, TransformerMixin):
    """Train 기준 최댓값이 threshold를 넘는 거대 스케일 변수만 선별해 log1p 압축."""

    def __init__(self, threshold=1.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.log_cols_ = [col for col in X.columns if X[col].max() > self.threshold]
        return self

    def transform(self, X):
        X_trans = X.copy()
        for col in self.log_cols_:
            if col in X_trans.columns:
                X_trans[col] = np.log1p(np.clip(X_trans[col], a_min=0, a_max=None))
        return X_trans


class TopKInteractionTransformer(BaseEstimator, TransformerMixin):
    """Train 데이터에서 타깃과 상관계수 절댓값이 가장 높은 상위 K개 변수의 2차 교호작용/제곱항 생성."""

    def __init__(self, top_k=24, include_squares=True):
        self.top_k = top_k
        self.include_squares = include_squares

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        X_centered = X_arr - X_arr.mean(axis=0)
        y_centered = y_arr - y_arr.mean()
        denom = np.sqrt((X_centered ** 2).sum(axis=0) * (y_centered ** 2).sum())
        corrs = np.divide(
            X_centered.T @ y_centered,
            denom,
            out=np.zeros(X_arr.shape[1]),
            where=(denom != 0),
        )

        k = min(self.top_k, X_arr.shape[1])
        self.top_indices_ = np.argsort(np.abs(corrs))[-k:]

        self.poly_ = PolynomialFeatures(
            degree=2,
            interaction_only=not self.include_squares,
            include_bias=False,
        )
        self.poly_.fit(X_arr[:, self.top_indices_])
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        poly_out = self.poly_.transform(X_arr[:, self.top_indices_])
        # 앞쪽 K개는 기존 1차 변수와 중복되므로 새로 생성된 2차 항만 결합
        new_features = poly_out[:, len(self.top_indices_):]
        return np.hstack([X_arr, new_features])

    def get_feature_names(self, input_feature_names):
        """회귀 계수 해석을 위해 기존 변수명 + 신규 2차 항 변수명 리스트 반환."""
        base_names = list(input_feature_names)
        selected_names = [base_names[i] for i in self.top_indices_]
        poly_names = self.poly_.get_feature_names_out(selected_names)
        new_names = list(poly_names[len(self.top_indices_):])
        return base_names + new_names


def oversample_minority(X, y, target_ratio=0.12, random_state=DEFAULT_RANDOM_STATE):
    """순수 NumPy 기반 학습 전용 소수 클래스 복원 추출 함수."""
    rng = np.random.RandomState(random_state)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    n_neg = len(neg_idx)
    n_pos_target = int(n_neg * target_ratio / (1 - target_ratio))
    sampled_pos_idx = rng.choice(pos_idx, size=n_pos_target, replace=True)

    combined_idx = np.concatenate([neg_idx, sampled_pos_idx])
    rng.shuffle(combined_idx)
    return X.iloc[combined_idx].reset_index(drop=True), y.iloc[combined_idx].reset_index(drop=True)


def make_classifier(random_state=DEFAULT_RANDOM_STATE, class_weight=None):
    """고정 Elastic Net 로지스틱 회귀 분류기 생성."""
    return LogisticRegression(
        penalty="elasticnet",
        l1_ratio=0.5,
        C=1,
        solver="saga",
        max_iter=10000,
        random_state=random_state,
        class_weight=class_weight,
    )


def build_pipeline(
    use_dropper=True,
    use_log=True,
    use_quantile=True,
    use_interaction=True,
    top_k=24,
    cols_to_drop=None,
    random_state=DEFAULT_RANDOM_STATE,
    class_weight=None,
):
    """전처리 모듈과 Elastic Net 분류기를 결합한 sklearn Pipeline 생성."""
    steps = []
    if use_dropper:
        steps.append(("dropper", ColumnDropper(cols_to_drop=cols_to_drop)))
    if use_log:
        steps.append(("log_trans", SelectiveLogTransformer(threshold=1.0)))
    steps.append(("imputer", SimpleImputer(strategy="median")))
    if use_quantile:
        steps.append(
            ("normal_trans", QuantileTransformer(output_distribution="normal", random_state=random_state))
        )
    if use_interaction:
        steps.append(("interaction", TopKInteractionTransformer(top_k=top_k, include_squares=True)))
    steps.append(("scaler", StandardScaler()))
    steps.append(("model", make_classifier(random_state=random_state, class_weight=class_weight)))
    return Pipeline(steps)
