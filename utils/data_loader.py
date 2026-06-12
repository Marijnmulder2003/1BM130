import pandas as pd
import json


REQUIRED_COLUMNS = [
    "wijkcode",
    "wijknaam",
    "access_score",
    "usage_score",
    "access_usage_gap",
    "policy_category",
    "hospital_score",
    "gp_score",
    "primary_school_score",
    "secondary_school_score",
    "mbo_hbo_wo_score",
    "supermarket_score",
]


OPTIONAL_COLUMNS = [
    "total_amenity_trips",
    "local_bike_trips",
    "reliable",
    "modal_income_group",
    "access_rank",
    "usage_rank",
]


POLICY_CATEGORY_ORDER = [
    "Environmental success",
    "Policy opportunity",
    "Underserved area",
    "Behavioural strength despite lower access",
    "Insufficient usage data",
]


AMENITY_COLUMNS = {
    "Hospital": "hospital_score",
    "GP": "gp_score",
    "Primary school": "primary_school_score",
    "Secondary school": "secondary_school_score",
    "MBO/HBO/WO": "mbo_hbo_wo_score",
    "Supermarket": "supermarket_score",
}


def load_dashboard_data(path="data/dashboard_data.csv"):
    """
    Load and validate the prepared Topic 3 dashboard dataset.

    The app should only use this prepared dashboard-level dataset.
    Raw ODiN, CBS, OSM, and OD-matrix files should not be loaded inside Streamlit.
    """

    df = pd.read_csv(path)

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing_required:
        raise ValueError(
            "dashboard_data.csv is missing required columns: "
            + ", ".join(missing_required)
        )

    if df.empty:
        raise ValueError("dashboard_data.csv is empty.")

    if df["wijknaam"].duplicated().any():
        duplicated = df.loc[df["wijknaam"].duplicated(), "wijknaam"].tolist()
        raise ValueError(f"Duplicate wijk names found: {duplicated}")

    # Enforce stable types
    df["wijkcode"] = df["wijkcode"].astype(str)
    df["wijknaam"] = df["wijknaam"].astype(str)

    # Make sure numeric columns are numeric
    numeric_cols = [
        "access_score",
        "usage_score",
        "access_usage_gap",
        "hospital_score",
        "gp_score",
        "primary_school_score",
        "secondary_school_score",
        "mbo_hbo_wo_score",
        "supermarket_score",
        "total_amenity_trips",
        "local_bike_trips",
        "access_rank",
        "usage_rank",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill display fields
    if "modal_income_group" in df.columns:
        df["modal_income_group"] = df["modal_income_group"].fillna("Unknown")
    else:
        df["modal_income_group"] = "Unknown"

    if "reliable" in df.columns:
        df["reliable"] = df["reliable"].fillna(False).astype(bool)
    else:
        df["reliable"] = False

    return df


def get_city_summary(df):
    """
    Create high-level KPI values for the dashboard overview tab.
    """

    summary = {
        "n_wijken": len(df),
        "mean_access": df["access_score"].mean(),
        "mean_usage": df["usage_score"].mean(skipna=True),
        "n_policy_opportunity": (df["policy_category"] == "Policy opportunity").sum(),
        "n_underserved": (df["policy_category"] == "Underserved area").sum(),
        "n_missing_usage": df["usage_score"].isna().sum(),
    }

    return summary


def get_amenity_audit(row):
    """
    Return the selected wijk's amenity category scores in sorted order.
    """

    audit_df = pd.DataFrame({
        "Amenity": list(AMENITY_COLUMNS.keys()),
        "Score": [row[col] for col in AMENITY_COLUMNS.values()]
    })

    audit_df = audit_df.sort_values("Score", ascending=True).reset_index(drop=True)

    return audit_df


def get_weakest_amenity(row):
    """
    Return the lowest-scoring amenity category for the selected wijk.
    """

    audit_df = get_amenity_audit(row)
    return audit_df.iloc[0]["Amenity"]

def load_wijk_geometry(path="data/wijk_geometry.geojson"):
    """
    Load wijk-level GeoJSON geometry for the dashboard map.
    """

    with open(path, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    return geojson