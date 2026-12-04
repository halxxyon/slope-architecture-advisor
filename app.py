import joblib
import pandas as pd


def recommend_structural_style(site_slope_deg: float, predicted_suitability: float) -> str:
    """세부 기능 1: 대지 경사각과 예측 적합도 지수 기반 건축 구조 양식을 추천한다."""
    if site_slope_deg < 8.0:
        recommended_style = "평탄지 철근콘크리트(RC) 매트기초형"
    elif site_slope_deg <= 18.0:
        recommended_style = "경사 대응 스킵플로어(Skip-Floor) 단차형"
    else:
        recommended_style = "고경사 필로티·피어(Pier) 지지형"
    return f"{recommended_style} (예측 적합도 지수: {predicted_suitability:.1f} / 100.0)"


def calculate_foundation_cost(
    site_slope_deg: float, soil_bearing_kpa: float, lot_depth_m: float
) -> tuple[float, float]:
    """세부 기능 2: 예상 기초·토공비(만 원)와 옹벽·보강 비율(%)을 계산한다."""
    retaining_wall_ratio = min(
        85.0,
        max(5.0, site_slope_deg * 2.1 + max(0.0, 180.0 - soil_bearing_kpa) * 0.08),
    )
    estimated_foundation_cost_krw = (
        2500.0
        + site_slope_deg * 145.0
        + lot_depth_m * 38.0
        + max(0.0, 220.0 - soil_bearing_kpa) * 12.0
    )
    return round(estimated_foundation_cost_krw, 1), round(retaining_wall_ratio, 1)


def evaluate_construction_safety(
    site_slope_deg: float, seismic_zone_idx: int, rain_load_mm: float
) -> tuple[str, float]:
    """세부 기능 3: 시공 난이도 등급과 사면 안정 여유도를 산출한다."""
    risk_score = (
        site_slope_deg * 1.4
        + (seismic_zone_idx - 1) * 12.0
        + max(0.0, rain_load_mm - 80.0) * 0.25
    )
    slope_stability_margin = max(0.8, round(2.5 - (risk_score / 45.0), 2))

    if risk_score < 22.0:
        construction_risk_level = "안정 (표준 공정 적용 가능)"
    elif risk_score < 42.0:
        construction_risk_level = "주의 (배수 및 단계 굴착 관리 필요)"
    else:
        construction_risk_level = "고난이도 (구조기술사 검토 및 보강 공법 필수)"
    return construction_risk_level, slope_stability_margin


def prompt_float(message: str, min_val: float, max_val: float) -> float:
    """입력 범위 검증을 포함한 실수 입력 함수."""
    while True:
        try:
            val = float(input(message))
            if min_val <= val <= max_val:
                return val
            print(f"입력 범위는 {min_val} ~ {max_val} 사이여야 합니다. 다시 입력하세요.")
        except ValueError:
            print("숫자 형식으로 올바르게 입력하세요.")


def prompt_int_choice(message: str, valid_values: set[int]) -> int:
    """허용된 정수 선택지 검증 입력 함수."""
    while True:
        try:
            val = int(input(message))
            if val in valid_values:
                return val
            print(f"허용된 값 {sorted(valid_values)} 중 하나를 입력하세요.")
        except ValueError:
            print("정수 형식으로 올바르게 입력하세요.")


def main() -> None:
    bundle = joblib.load("model_bundle.joblib")
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    print("==========================================================")
    print(" 대지 각도별 건축 구조 양식 추천 CLI 서비스")
    print(f" 적용 모델: {bundle['best_model_name']} (테스트 R2: {bundle['test_r2'] * 100:.2f}%)")
    print("==========================================================")

    site_slope_deg = prompt_float("1) 대지 경사각 (도, 0.0~40.0): ", 0.0, 40.0)
    soil_bearing_kpa = prompt_float("2) 지반 허용 지지력 (kPa, 90.0~340.0): ", 90.0, 340.0)
    lot_depth_m = prompt_float("3) 대지 깊이 (m, 12.0~38.0): ", 12.0, 38.0)
    seismic_zone_idx = prompt_int_choice("4) 내진 구역 지수 (1:낮음, 2:보통, 3:높음): ", {1, 2, 3})
    rain_load_mm = prompt_float("5) 설계 강우 부하 (mm/h, 45.0~150.0): ", 45.0, 150.0)

    input_df = pd.DataFrame([{
        "site_slope_deg": site_slope_deg,
        "soil_bearing_kpa": soil_bearing_kpa,
        "lot_depth_m": lot_depth_m,
        "seismic_zone_idx": seismic_zone_idx,
        "rain_load_mm": rain_load_mm,
    }])[feature_cols]

    predicted_suitability = float(model.predict(input_df)[0])

    style_result = recommend_structural_style(site_slope_deg, predicted_suitability)
    foundation_cost, wall_ratio = calculate_foundation_cost(
        site_slope_deg, soil_bearing_kpa, lot_depth_m
    )
    risk_level, stability_margin = evaluate_construction_safety(
        site_slope_deg, seismic_zone_idx, rain_load_mm
    )

    print("\n--- [예측 및 분석 결과] ---")
    print(f"[기능 1] 건축 구조 양식 추천 : {style_result}")
    print(f"[기능 2] 기초·토공 예상 비용 : {foundation_cost:,.1f}만 원 (보강·옹벽 비율: {wall_ratio}%)")
    print(f"[기능 3] 시공 난이도 및 안전 : {risk_level} | 사면 안정 여유도: {stability_margin}")


if __name__ == "__main__":
    main()
