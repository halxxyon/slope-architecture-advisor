import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_site_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
	"""대지 각도 및 지반·환경 조건 기반 회귀 학습용 데이터셋을 생성한다."""
	rng = np.random.default_rng(random_state)

	site_slope_deg = rng.uniform(0.0, 40.0, n_samples)
	soil_bearing_kpa = rng.uniform(90.0, 340.0, n_samples)
	lot_depth_m = rng.uniform(12.0, 38.0, n_samples)
	seismic_zone_idx = rng.integers(1, 4, n_samples)
	rain_load_mm = rng.uniform(45.0, 150.0, n_samples)

	raw_suitability_score = (
		88.0
		- 0.85 * site_slope_deg
		+ 0.06 * soil_bearing_kpa
		- 0.25 * np.maximum(0.0, lot_depth_m - 25.0)
		- 4.5 * (seismic_zone_idx - 1)
		- 0.08 * np.maximum(0.0, rain_load_mm - 90.0)
		+ rng.normal(0.0, 1.8, n_samples)
	)
	structural_suitability_score = np.clip(raw_suitability_score, 10.0, 99.0)

	return pd.DataFrame({
		"site_slope_deg": site_slope_deg,
		"soil_bearing_kpa": soil_bearing_kpa,
		"lot_depth_m": lot_depth_m,
		"seismic_zone_idx": seismic_zone_idx,
		"rain_load_mm": rain_load_mm,
		"structural_suitability_score": structural_suitability_score,
	})


def train_and_save_model(output_path: str = "model_bundle.joblib") -> None:
	"""전처리·다중 알고리즘 비교·하이퍼파라미터 튜닝 후 최고 모델을 joblib로 저장한다."""
	df = build_site_dataset()
	feature_cols = [
		"site_slope_deg",
		"soil_bearing_kpa",
		"lot_depth_m",
		"seismic_zone_idx",
		"rain_load_mm",
	]
	target_col = "structural_suitability_score"

	X = df[feature_cols]
	y = df[target_col]

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.2, random_state=42
	)

	# 알고리즘 1: RandomForestRegressor + StandardScaler + GridSearchCV
	rf_pipeline = Pipeline([
		("scaler", StandardScaler()),
		("regressor", RandomForestRegressor(random_state=42)),
	])
	rf_grid = GridSearchCV(
		rf_pipeline,
		param_grid={
			"regressor__n_estimators": [150, 250],
			"regressor__max_depth": [8, 14, None],
		},
		cv=3,
		scoring="r2",
		n_jobs=-1,
	)
	rf_grid.fit(X_train, y_train)

	# 알고리즘 2: GradientBoostingRegressor + StandardScaler + GridSearchCV
	gb_pipeline = Pipeline([
		("scaler", StandardScaler()),
		("regressor", GradientBoostingRegressor(random_state=42)),
	])
	gb_grid = GridSearchCV(
		gb_pipeline,
		param_grid={
			"regressor__n_estimators": [150, 250],
			"regressor__learning_rate": [0.05, 0.1],
			"regressor__max_depth": [3, 5],
		},
		cv=3,
		scoring="r2",
		n_jobs=-1,
	)
	gb_grid.fit(X_train, y_train)

	candidates = {
		"RandomForestRegressor": rf_grid.best_estimator_,
		"GradientBoostingRegressor": gb_grid.best_estimator_,
	}

	best_model_name = ""
	best_model = None
	best_r2 = -1.0

	for name, estimator in candidates.items():
		y_pred = estimator.predict(X_test)
		r2 = float(r2_score(y_test, y_pred))
		mae = float(mean_absolute_error(y_test, y_pred))
		print(f"[{name}] 테스트 R2: {r2:.4f} ({r2 * 100:.2f}%), MAE: {mae:.2f}")
		if r2 > best_r2:
			best_r2 = r2
			best_model_name = name
			best_model = estimator

	bundle = {
		"model": best_model,
		"best_model_name": best_model_name,
		"test_r2": best_r2,
		"feature_cols": feature_cols,
		"target_col": target_col,
	}
	joblib.dump(bundle, output_path)
	print(f"모델 저장 완료: {output_path} | 선택 모델: {best_model_name} | R2: {best_r2 * 100:.2f}%")


if __name__ == "__main__":
	train_and_save_model()
