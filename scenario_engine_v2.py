import json
import numpy as np
import pandas as pd


ALL_CATEGORIES = [
    "hospital",
    "gp",
    "primary_school",
    "secondary_school",
    "mbo_hbo_wo",
    "supermarket",
]

AMENITY_LABELS = {
    "hospital": "Hospital",
    "gp": "GP",
    "primary_school": "Primary school",
    "secondary_school": "Secondary school",
    "mbo_hbo_wo": "MBO/HBO/WO",
    "supermarket": "Supermarket",
}


def load_access_scenario_data(
    buurt_path="data/dashboard_buurt_inputs.csv",
    pairs_path="data/reachable_buurt_pairs.csv",
    weights_path="data/amenity_weights.json",
):
    buurt_df = pd.read_csv(buurt_path)
    reachable_pairs = pd.read_csv(pairs_path)

    with open(weights_path, "r") as f:
        amenity_weights = json.load(f)

    buurt_df["buurtcode"] = buurt_df["buurtcode"].astype(str)
    buurt_df["wijkcode"] = buurt_df["wijkcode"].astype(str)

    reachable_pairs["origin_buurtcode"] = reachable_pairs["origin_buurtcode"].astype(str)
    reachable_pairs["destination_buurtcode"] = reachable_pairs["destination_buurtcode"].astype(str)

    if "wijknaam2025" not in buurt_df.columns:
        buurt_df["wijknaam2025"] = buurt_df["wijkcode"]

    if "buurtnaam" not in buurt_df.columns:
        buurt_df["buurtnaam"] = buurt_df["buurtcode"]

    for cat in ALL_CATEGORIES:
        in_col = f"{cat}_in_buurt"
        reach_col = f"{cat}_reachable"

        if in_col not in buurt_df.columns:
            buurt_df[in_col] = 0

        if reach_col not in buurt_df.columns:
            buurt_df[reach_col] = 0

        buurt_df[in_col] = pd.to_numeric(
            buurt_df[in_col],
            errors="coerce",
        ).fillna(0)

        buurt_df[reach_col] = pd.to_numeric(
            buurt_df[reach_col],
            errors="coerce",
        ).fillna(0)

    if "total_amenities_in_buurt" not in buurt_df.columns:
        buurt_df["total_amenities_in_buurt"] = buurt_df[
            [f"{cat}_in_buurt" for cat in ALL_CATEGORIES]
        ].sum(axis=1)

    if "total_amenities_reachable" not in buurt_df.columns:
        buurt_df["total_amenities_reachable"] = buurt_df[
            [f"{cat}_reachable" for cat in ALL_CATEGORIES]
        ].sum(axis=1)

    buurt_df["total_amenities_in_buurt"] = pd.to_numeric(
        buurt_df["total_amenities_in_buurt"],
        errors="coerce",
    ).fillna(0)

    buurt_df["total_amenities_reachable"] = pd.to_numeric(
        buurt_df["total_amenities_reachable"],
        errors="coerce",
    ).fillna(0)

    if "population" not in buurt_df.columns:
        buurt_df["population"] = 1

    buurt_df["population"] = pd.to_numeric(
        buurt_df["population"],
        errors="coerce",
    ).fillna(0)

    return buurt_df, reachable_pairs, amenity_weights


def calculate_access_scores(
    df,
    amenity_weights,
    reference_distributions=None,
    return_reference_distributions=False,
):
    """
    Scenario-safe relative access score.

    The score remains relative to Eindhoven buurten, but the reference
    distribution is fixed at the baseline situation.

    Before:
        score = percentile position within baseline reachable amenities.

    After:
        score = percentile position compared to the same baseline distribution.

    This means:
    - unchanged buurten keep the same score
    - buurten with more reachable amenities improve
    - no buurt decreases only because another buurt improved
    """
    df = df.copy()

    if reference_distributions is None:
        reference_distributions = {}

        for cat in ALL_CATEGORIES:
            reachable_col = f"{cat}_reachable"

            reference_distributions[cat] = (
                pd.to_numeric(df[reachable_col], errors="coerce")
                .fillna(0)
                .sort_values()
                .to_numpy()
            )

    for cat in ALL_CATEGORIES:
        reachable_col = f"{cat}_reachable"
        score_col = f"{cat}_score"

        baseline_values = reference_distributions[cat]

        values = (
            pd.to_numeric(df[reachable_col], errors="coerce")
            .fillna(0)
            .to_numpy()
        )

        if len(baseline_values) == 0:
            df[score_col] = 0
        else:
            df[score_col] = (
                np.searchsorted(baseline_values, values, side="right")
                / len(baseline_values)
                * 100
            )

        df[score_col] = df[score_col].clip(lower=0, upper=100)

    df["access_score"] = 0.0

    for cat in ALL_CATEGORIES:
        df["access_score"] += df[f"{cat}_score"] * float(amenity_weights[cat])

    if return_reference_distributions:
        return df, reference_distributions

    return df


def weighted_average(group, value_col, weight_col="population"):
    values = group[value_col].fillna(0)
    weights = group[weight_col].fillna(0).clip(lower=0.1)

    return np.average(values, weights=weights)


def aggregate_to_wijk(df):
    """
    Aggregate buurt-level data to wijk-level.

    Physical amenity counts are summed.
    Reachable amenities and access scores are population-weighted averages.
    """
    rows = []

    for wijkcode, group in df.groupby("wijkcode"):
        row = {
            "wijkcode": wijkcode,
            "wijknaam2025": group["wijknaam2025"].iloc[0],
            "population": group["population"].sum(),
            "total_amenities_in_wijk": group["total_amenities_in_buurt"].sum(),
            "total_reachable_amenities_in_wijk": weighted_average(
                group,
                "total_amenities_reachable",
            ),
            "access_score": weighted_average(group, "access_score"),
        }

        for cat in ALL_CATEGORIES:
            row[f"{cat}_total"] = group[f"{cat}_in_buurt"].sum()
            row[f"{cat}_reachable"] = weighted_average(group, f"{cat}_reachable")
            row[f"{cat}_score"] = weighted_average(group, f"{cat}_score")

        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_to_eindhoven(df):
    row = {
        "area": "Eindhoven",
        "population": df["population"].sum(),
        "total_amenities_in_eindhoven": df["total_amenities_in_buurt"].sum(),
        "total_reachable_amenities_in_eindhoven": weighted_average(
            df,
            "total_amenities_reachable",
        ),
        "access_score": weighted_average(df, "access_score"),
    }

    for cat in ALL_CATEGORIES:
        row[f"{cat}_total"] = df[f"{cat}_in_buurt"].sum()
        row[f"{cat}_reachable"] = weighted_average(df, f"{cat}_reachable")
        row[f"{cat}_score"] = weighted_average(df, f"{cat}_score")

    return pd.Series(row)


def add_buurt_change_columns(after_buurt_df, before_buurt_df):
    """
    Add change columns to after_buurt_df.

    Output includes:
    - access_change
    - total_amenities_change
    - total_reachable_amenities_change
    - per amenity type:
        - [cat]_change
        - [cat]_reachable_change
        - [cat]_score_change
    """
    after = after_buurt_df.copy()
    before = before_buurt_df.copy()

    key = "buurtcode"

    before_cols = [
        key,
        "total_amenities_in_buurt",
        "total_amenities_reachable",
        "access_score",
    ]

    for cat in ALL_CATEGORIES:
        before_cols += [
            f"{cat}_in_buurt",
            f"{cat}_reachable",
            f"{cat}_score",
        ]

    before_small = before[before_cols].copy()

    before_small = before_small.rename(
        columns={
            col: f"{col}_before"
            for col in before_small.columns
            if col != key
        }
    )

    after = after.merge(before_small, on=key, how="left")

    after["access_change"] = (
        after["access_score"] - after["access_score_before"]
    )

    after["total_amenities_change"] = (
        after["total_amenities_in_buurt"]
        - after["total_amenities_in_buurt_before"]
    )

    after["total_reachable_amenities_change"] = (
        after["total_amenities_reachable"]
        - after["total_amenities_reachable_before"]
    )

    for cat in ALL_CATEGORIES:
        after[f"{cat}_change"] = (
            after[f"{cat}_in_buurt"] - after[f"{cat}_in_buurt_before"]
        )

        after[f"{cat}_reachable_change"] = (
            after[f"{cat}_reachable"] - after[f"{cat}_reachable_before"]
        )

        after[f"{cat}_score_change"] = (
            after[f"{cat}_score"] - after[f"{cat}_score_before"]
        )

    before_suffix_cols = [
        col for col in after.columns
        if col.endswith("_before")
    ]

    after = after.drop(columns=before_suffix_cols)

    return after


def add_wijk_change_columns(after_wijk_df, before_wijk_df):
    """
    Add change columns to after_wijk_df.

    Output includes:
    - access_change
    - total_amenities_change
    - total_reachable_amenities_change
    - per amenity type:
        - [cat]_change
        - [cat]_reachable_change
        - [cat]_score_change
    """
    after = after_wijk_df.copy()
    before = before_wijk_df.copy()

    key = "wijkcode"

    before_cols = [
        key,
        "total_amenities_in_wijk",
        "total_reachable_amenities_in_wijk",
        "access_score",
    ]

    for cat in ALL_CATEGORIES:
        before_cols += [
            f"{cat}_total",
            f"{cat}_reachable",
            f"{cat}_score",
        ]

    before_small = before[before_cols].copy()

    before_small = before_small.rename(
        columns={
            col: f"{col}_before"
            for col in before_small.columns
            if col != key
        }
    )

    after = after.merge(before_small, on=key, how="left")

    after["access_change"] = (
        after["access_score"] - after["access_score_before"]
    )

    after["total_amenities_change"] = (
        after["total_amenities_in_wijk"]
        - after["total_amenities_in_wijk_before"]
    )

    after["total_reachable_amenities_change"] = (
        after["total_reachable_amenities_in_wijk"]
        - after["total_reachable_amenities_in_wijk_before"]
    )

    for cat in ALL_CATEGORIES:
        after[f"{cat}_change"] = (
            after[f"{cat}_total"] - after[f"{cat}_total_before"]
        )

        after[f"{cat}_reachable_change"] = (
            after[f"{cat}_reachable"] - after[f"{cat}_reachable_before"]
        )

        after[f"{cat}_score_change"] = (
            after[f"{cat}_score"] - after[f"{cat}_score_before"]
        )

    before_suffix_cols = [
        col for col in after.columns
        if col.endswith("_before")
    ]

    after = after.drop(columns=before_suffix_cols)

    return after


def make_result_table(before_wijk_df, after_wijk_df, before_ehv, after_ehv):
    """
    Long-format result table for optional debugging.

    This contains Eindhoven rows and all wijk rows.
    """
    rows = []

    def add_row(level, area, metric, before, after):
        rows.append({
            "Level": level,
            "Area": area,
            "Metric": metric,
            "Before": before,
            "After": after,
            "Change": after - before,
        })

    # Eindhoven rows
    add_row(
        "Eindhoven",
        "Eindhoven",
        "Total amenities in Eindhoven",
        before_ehv["total_amenities_in_eindhoven"],
        after_ehv["total_amenities_in_eindhoven"],
    )

    add_row(
        "Eindhoven",
        "Eindhoven",
        "Total reachable amenities in Eindhoven",
        before_ehv["total_reachable_amenities_in_eindhoven"],
        after_ehv["total_reachable_amenities_in_eindhoven"],
    )

    add_row(
        "Eindhoven",
        "Eindhoven",
        "Total access score",
        before_ehv["access_score"],
        after_ehv["access_score"],
    )

    for cat in ALL_CATEGORIES:
        label = AMENITY_LABELS[cat]

        add_row(
            "Eindhoven",
            "Eindhoven",
            f"{label} amenities in Eindhoven",
            before_ehv[f"{cat}_total"],
            after_ehv[f"{cat}_total"],
        )

        add_row(
            "Eindhoven",
            "Eindhoven",
            f"{label} reachable amenities in Eindhoven",
            before_ehv[f"{cat}_reachable"],
            after_ehv[f"{cat}_reachable"],
        )

        add_row(
            "Eindhoven",
            "Eindhoven",
            f"{label} access score",
            before_ehv[f"{cat}_score"],
            after_ehv[f"{cat}_score"],
        )

    # All wijk rows
    for _, before_wijk in before_wijk_df.iterrows():
        wijkcode = before_wijk["wijkcode"]
        after_match = after_wijk_df[after_wijk_df["wijkcode"] == wijkcode]

        if after_match.empty:
            continue

        after_wijk = after_match.iloc[0]
        wijknaam = after_wijk["wijknaam2025"]

        add_row(
            "Wijk",
            wijknaam,
            "Total amenities in wijk",
            before_wijk["total_amenities_in_wijk"],
            after_wijk["total_amenities_in_wijk"],
        )

        add_row(
            "Wijk",
            wijknaam,
            "Total reachable amenities in wijk",
            before_wijk["total_reachable_amenities_in_wijk"],
            after_wijk["total_reachable_amenities_in_wijk"],
        )

        add_row(
            "Wijk",
            wijknaam,
            "Total access score",
            before_wijk["access_score"],
            after_wijk["access_score"],
        )

        for cat in ALL_CATEGORIES:
            label = AMENITY_LABELS[cat]

            add_row(
                "Wijk",
                wijknaam,
                f"{label} amenities in wijk",
                before_wijk[f"{cat}_total"],
                after_wijk[f"{cat}_total"],
            )

            add_row(
                "Wijk",
                wijknaam,
                f"{label} reachable amenities in wijk",
                before_wijk[f"{cat}_reachable"],
                after_wijk[f"{cat}_reachable"],
            )

            add_row(
                "Wijk",
                wijknaam,
                f"{label} access score",
                before_wijk[f"{cat}_score"],
                after_wijk[f"{cat}_score"],
            )

    return pd.DataFrame(rows)


def simulate_multiple_amenity_additions(
    buurt_df,
    reachable_pairs,
    amenity_weights,
    interventions,
):
    """
    Run multiple amenity additions across different wijken and buurten.

    Important:
    - before scores are calculated using the original Eindhoven distribution
    - after scores are compared to the same original Eindhoven distribution
    - unchanged buurten/wijken should therefore not decrease
    """

    if not interventions:
        raise ValueError("No interventions provided.")

    # --------------------------------------------------------
    # 1. Baseline calculation
    # --------------------------------------------------------

    before_buurt_df, reference_distributions = calculate_access_scores(
        buurt_df.copy(),
        amenity_weights,
        return_reference_distributions=True,
    )

    before_wijk_df = aggregate_to_wijk(before_buurt_df)
    before_ehv = aggregate_to_eindhoven(before_buurt_df)

    after_buurt_df = before_buurt_df.copy()

    all_affected_buurten = set()
    cleaned_interventions = []

    # --------------------------------------------------------
    # 2. Apply all interventions
    # --------------------------------------------------------

    for intervention in interventions:
        selected_wijkcode = str(intervention["wijkcode"])
        selected_buurtcode = str(intervention["buurtcode"])
        selected_amenity = intervention["amenity"]
        n_added = int(intervention["n_added"])

        if selected_amenity not in ALL_CATEGORIES:
            raise ValueError(f"Unknown amenity type: {selected_amenity}")

        if n_added <= 0:
            raise ValueError("n_added must be larger than 0.")

        in_buurt_col = f"{selected_amenity}_in_buurt"
        reachable_col = f"{selected_amenity}_reachable"

        # Physical addition in selected buurt
        after_buurt_df.loc[
            after_buurt_df["buurtcode"] == selected_buurtcode,
            in_buurt_col,
        ] += n_added

        after_buurt_df.loc[
            after_buurt_df["buurtcode"] == selected_buurtcode,
            "total_amenities_in_buurt",
        ] += n_added

        # All origin buurten that can reach the selected destination buurt
        affected_buurten = reachable_pairs.loc[
            reachable_pairs["destination_buurtcode"] == selected_buurtcode,
            "origin_buurtcode",
        ].astype(str).unique()

        all_affected_buurten.update(affected_buurten)

        # Reachable count increases for all affected origin buurten
        after_buurt_df.loc[
            after_buurt_df["buurtcode"].isin(affected_buurten),
            reachable_col,
        ] += n_added

        after_buurt_df.loc[
            after_buurt_df["buurtcode"].isin(affected_buurten),
            "total_amenities_reachable",
        ] += n_added

        buurt_match = after_buurt_df[
            after_buurt_df["buurtcode"] == selected_buurtcode
        ]

        wijk_match = after_buurt_df[
            after_buurt_df["wijkcode"] == selected_wijkcode
        ]

        cleaned_interventions.append({
            "wijkcode": selected_wijkcode,
            "wijknaam2025": (
                wijk_match["wijknaam2025"].iloc[0]
                if len(wijk_match)
                else selected_wijkcode
            ),
            "buurtcode": selected_buurtcode,
            "buurtnaam": (
                buurt_match["buurtnaam"].iloc[0]
                if "buurtnaam" in after_buurt_df.columns and len(buurt_match)
                else selected_buurtcode
            ),
            "amenity": selected_amenity,
            "amenity_label": AMENITY_LABELS[selected_amenity],
            "n_added": n_added,
            "affected_buurten": len(affected_buurten),
        })

    # --------------------------------------------------------
    # 3. Recalculate after scores using old baseline distribution
    # --------------------------------------------------------

    after_buurt_df = calculate_access_scores(
        after_buurt_df,
        amenity_weights,
        reference_distributions=reference_distributions,
    )

    after_wijk_df = aggregate_to_wijk(after_buurt_df)
    after_ehv = aggregate_to_eindhoven(after_buurt_df)

    # --------------------------------------------------------
    # 4. Add change columns
    # --------------------------------------------------------

    after_buurt_df = add_buurt_change_columns(
        after_buurt_df=after_buurt_df,
        before_buurt_df=before_buurt_df,
    )

    after_wijk_df = add_wijk_change_columns(
        after_wijk_df=after_wijk_df,
        before_wijk_df=before_wijk_df,
    )

    result_table = make_result_table(
        before_wijk_df=before_wijk_df,
        after_wijk_df=after_wijk_df,
        before_ehv=before_ehv,
        after_ehv=after_ehv,
    )

    # Affected wijken = wijken where the wijk access score changed.
    # With the fixed baseline method this should normally mean positive change.
    affected_wijken = after_wijk_df.loc[
        after_wijk_df["access_change"].abs() > 0.0001,
        "wijkcode",
    ].nunique()

    intervention_table = pd.DataFrame(cleaned_interventions)

    used_amenities = sorted(
        set(i["amenity"] for i in cleaned_interventions)
    )

    impact_summary = {
        "n_interventions": len(cleaned_interventions),
        "affected_buurten": len(all_affected_buurten),
        "affected_wijken": affected_wijken,
        "used_amenities": [AMENITY_LABELS[a] for a in used_amenities],
    }

    return {
        "result_table": result_table,
        "intervention_table": intervention_table,
        "impact_summary": impact_summary,
        "before_buurt_df": before_buurt_df,
        "after_buurt_df": after_buurt_df,
        "before_wijk_df": before_wijk_df,
        "after_wijk_df": after_wijk_df,
        "before_eindhoven": before_ehv,
        "after_eindhoven": after_ehv,
    }