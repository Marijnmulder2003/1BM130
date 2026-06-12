import os
import pandas as pd
import joblib
from itertools import product


# ------------------------------------------------------------
# Load trained Topic 2 model
# ------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
model_bundle = joblib.load(os.path.join(SCRIPT_DIR, "data", "gb_model_pipeline.pkl"))

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]


# ------------------------------------------------------------
# Purpose labels
# ------------------------------------------------------------

PURPOSE_LABELS = {
    5: "Afhalen/brengen",
    6: "Goederen",
    7: "Onderwijs",
    8: "Winkelen",
    9: "Visite",
    10: "Toeren/wandelen",
    11: "Sport/hobby",
    12: "Vrije tijd",
    13: "Diensten",
    14: "Ander doel",
}

PURPOSE_OPTIONS = {
    f"{code} - {label}": float(code)
    for code, label in PURPOSE_LABELS.items()
}


# ------------------------------------------------------------
# Dashboard categories
# ------------------------------------------------------------

AGE_GROUPS = [
    "Children (6-11)",
    "Youth (12-17)",
    "Young adult (18-29)",
    "Adult (30-44)",
    "Middle aged (45-59)",
    "Older adult (60-69)",
    "Senior (70+)"
]

INCOME_GROUPS = [
    "Low",
    "Middle-low",
    "Middle-high",
    "High"
]


# ------------------------------------------------------------
# Weighted ODiN code distributions from model dataset
# ------------------------------------------------------------

AGE_CODE_WEIGHTS = {
    "Adult (30-44)": [
        {"KLeeft": 8, "weight": 0.410476},
        {"KLeeft": 9, "weight": 0.268571},
        {"KLeeft": 10, "weight": 0.320952},
    ],
    "Children (6-11)": [
        {"KLeeft": 2, "weight": 0.637195},
        {"KLeeft": 3, "weight": 0.362805},
    ],
    "Middle aged (45-59)": [
        {"KLeeft": 11, "weight": 0.365193},
        {"KLeeft": 12, "weight": 0.355207},
        {"KLeeft": 13, "weight": 0.279601},
    ],
    "Older adult (60-69)": [
        {"KLeeft": 14, "weight": 0.482030},
        {"KLeeft": 15, "weight": 0.517970},
    ],
    "Senior (70+)": [
        {"KLeeft": 16, "weight": 0.405797},
        {"KLeeft": 17, "weight": 0.364130},
        {"KLeeft": 18, "weight": 0.230072},
    ],
    "Young adult (18-29)": [
        {"KLeeft": 6, "weight": 0.431818},
        {"KLeeft": 7, "weight": 0.568182},
    ],
    "Youth (12-17)": [
        {"KLeeft": 4, "weight": 0.483721},
        {"KLeeft": 5, "weight": 0.516279},
    ],
}

INCOME_CODE_WEIGHTS = {
    "High": [
        {"HHGestInkG": 10, "weight": 0.706507},
        {"HHGestInkG": 11, "weight": 0.293493},
    ],
    "Low": [
        {"HHGestInkG": 1, "weight": 0.422246},
        {"HHGestInkG": 2, "weight": 0.259179},
        {"HHGestInkG": 3, "weight": 0.318575},
    ],
    "Middle-high": [
        {"HHGestInkG": 7, "weight": 0.261189},
        {"HHGestInkG": 8, "weight": 0.362436},
        {"HHGestInkG": 9, "weight": 0.376376},
    ],
    "Middle-low": [
        {"HHGestInkG": 4, "weight": 0.327805},
        {"HHGestInkG": 5, "weight": 0.356098},
        {"HHGestInkG": 6, "weight": 0.316098},
    ],
}


# ------------------------------------------------------------
# PC4 values used as neighbourhood_proxy
# ------------------------------------------------------------

PC4_VALUES = [
    "0000", "1016", "1017", "1097", "1976", "2201", "2514", "2595",
    "2713", "2716", "2719", "2803", "2931", "3252", "3511", "3583",
    "3825", "3826", "4303", "4481", "5038", "5043", "5096", "5211",
    "5213", "5215", "5216", "5245", "5263", "5346", "5388", "5401",
    "5482", "5502", "5504", "5581", "5583", "5611", "5612", "5613",
    "5614", "5615", "5616", "5617", "5621", "5622", "5623", "5624",
    "5625", "5626", "5627", "5628", "5629", "5631", "5632", "5633",
    "5641", "5642", "5643", "5644", "5645", "5646", "5647", "5651",
    "5652", "5653", "5654", "5655", "5656", "5657", "5658", "5663",
    "5664", "5666", "5674", "5682", "5683", "5684", "5691", "5692",
    "5694", "5702", "5706", "5707", "5712", "5724", "5731", "5912",
    "5944", "6026", "6029", "6361", "6846", "7542"
]


# ------------------------------------------------------------
# Core prediction functions
# ------------------------------------------------------------

def make_weighted_input_rows(distance_km, doel, age_group, income_group, neighbourhood_proxy):
    """
    Creates multiple model input rows for one dashboard profile.

    The user selects age_group and income_group.
    Each of these groups contains multiple ODiN codes.
    The function predicts over all combinations of those underlying codes and gives
    each combination a weight based on observed frequencies in the model data.

    The model expects AfstV in hectometres:
    1 km = 10 hectometres
    3 km = AfstV 30
    """

    afstv = distance_km * 10
    rows = []

    for age_item, income_item in product(
        AGE_CODE_WEIGHTS[age_group],
        INCOME_CODE_WEIGHTS[income_group]
    ):
        combination_weight = age_item["weight"] * income_item["weight"]

        rows.append({
            "AfstV": afstv,
            "Doel": float(doel),
            "KLeeft": age_item["KLeeft"],
            "HHGestInkG": income_item["HHGestInkG"],
            "income_group": income_group,
            "age_group": age_group,
            "neighbourhood_proxy": str(neighbourhood_proxy),
            "_weight": combination_weight
        })

    return rows


def predict_profile(input_rows):
    """
    Predicts active mobility probability for a dashboard profile.

    The final probability is a weighted average over all internal ODiN
    age-income code combinations.
    """

    full_df = pd.DataFrame(input_rows)

    weights = full_df["_weight"].values
    input_df = full_df[feature_columns]

    probabilities = model.predict_proba(input_df)[:, 1]

    weighted_probability = (probabilities * weights).sum() / weights.sum()
    prediction = int(weighted_probability >= 0.5)

    return {
        "probability": weighted_probability,
        "prediction": prediction,
        "n_internal_profiles": len(input_df),
        "min_probability": probabilities.min(),
        "max_probability": probabilities.max()
    }


def distance_sensitivity(base_profile, distance_km_values):
    """
    Keeps all selected profile characteristics constant and varies only distance.
    """

    results = []

    for distance_km in distance_km_values:
        input_rows = make_weighted_input_rows(
            distance_km=distance_km,
            doel=base_profile["doel"],
            age_group=base_profile["age_group"],
            income_group=base_profile["income_group"],
            neighbourhood_proxy=base_profile["neighbourhood_proxy"]
        )

        result = predict_profile(input_rows)

        results.append({
            "distance_km": distance_km,
            "probability": result["probability"],
            "prediction": result["prediction"]
        })

    return pd.DataFrame(results)


def compare_trip_purposes(base_profile):
    """
    Keeps all selected profile characteristics constant and varies only trip purpose.
    """

    results = []

    for label, doel in PURPOSE_OPTIONS.items():
        input_rows = make_weighted_input_rows(
            distance_km=base_profile["distance_km"],
            doel=doel,
            age_group=base_profile["age_group"],
            income_group=base_profile["income_group"],
            neighbourhood_proxy=base_profile["neighbourhood_proxy"]
        )

        result = predict_profile(input_rows)

        results.append({
            "purpose_label": label,
            "Doel": float(doel),
            "probability": result["probability"],
            "prediction": result["prediction"]
        })

    return pd.DataFrame(results)


def compare_age_groups(base_profile):
    """
    Keeps all selected profile characteristics constant and varies only age group.
    """

    results = []

    for age_group in AGE_GROUPS:
        input_rows = make_weighted_input_rows(
            distance_km=base_profile["distance_km"],
            doel=base_profile["doel"],
            age_group=age_group,
            income_group=base_profile["income_group"],
            neighbourhood_proxy=base_profile["neighbourhood_proxy"]
        )

        result = predict_profile(input_rows)

        results.append({
            "age_group": age_group,
            "probability": result["probability"],
            "prediction": result["prediction"]
        })

    return pd.DataFrame(results)


def compare_income_groups(base_profile):
    """
    Keeps all selected profile characteristics constant and varies only income group.
    """

    results = []

    for income_group in INCOME_GROUPS:
        input_rows = make_weighted_input_rows(
            distance_km=base_profile["distance_km"],
            doel=base_profile["doel"],
            age_group=base_profile["age_group"],
            income_group=income_group,
            neighbourhood_proxy=base_profile["neighbourhood_proxy"]
        )

        result = predict_profile(input_rows)

        results.append({
            "income_group": income_group,
            "probability": result["probability"],
            "prediction": result["prediction"]
        })

    return pd.DataFrame(results)