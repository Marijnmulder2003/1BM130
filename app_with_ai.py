import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


from agent_v2 import ask_tab_agent
from utils.data_loader import (
    load_dashboard_data,
    load_wijk_geometry,
    get_city_summary,
    get_amenity_audit,
    AMENITY_COLUMNS,
)
from policy_logic import make_diagnosis, classify_priority

from prediction_engine import (
    make_weighted_input_rows,
    predict_profile,
    distance_sensitivity,
    compare_trip_purposes,
    compare_age_groups,
    compare_income_groups,
    PURPOSE_OPTIONS,
    AGE_GROUPS,
    INCOME_GROUPS,
    PC4_VALUES,
)

from scenario_engine_v2 import (
    load_access_scenario_data,
    calculate_access_scores,
    simulate_multiple_amenity_additions,
    ALL_CATEGORIES,
    AMENITY_LABELS,
)

# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Eindhoven Active Mobility Policy Tool",
    page_icon="🚲",
    layout="wide",
)

# ============================================================
# Data loading
# ============================================================

@st.cache_data
def load_data():
    return load_dashboard_data("data/dashboard_data.csv")


@st.cache_data
def load_geojson():
    return load_wijk_geometry("data/wijk_geometry.geojson")


@st.cache_data
def load_access_scenario_inputs():
    return load_access_scenario_data(
        buurt_path="data/dashboard_buurt_inputs.csv",
        pairs_path="data/reachable_buurt_pairs.csv",
        weights_path="data/amenity_weights.json",
    )


@st.cache_data
def load_optional_wijk_model_potential(path="data/wijk_model_potential.csv"):
    """Load optional wijk-level Topic 2 model output if it has been exported.

    The app should still run when this file does not exist yet.
    Expected useful columns include:
    wijkcode, n_model_trips, observed_active_share, predicted_active_share,
    prediction_gap, avg_trip_distance_km, median_trip_distance_km.
    """
    try:
        model_df = pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()

    if "wijkcode" in model_df.columns:
        model_df["wijkcode"] = model_df["wijkcode"].astype(str)

    return model_df


@st.cache_data
def load_optional_buurt_geometry(path="data/buurt_geometry.geojson"):
    """Load optional buurt-level geometry for the 10-minute bike-shed viewer.

    The bike-shed table still works without this file, but the polygon map needs
    buurt-level geometry. Expected feature properties include `buurtcode`,
    `bu_code`, or a similar CBS buurt identifier.
    """
    try:
        import json

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


df = load_data()
geojson = load_geojson()
buurt_geojson = load_optional_buurt_geometry()

wijk_model_potential = load_optional_wijk_model_potential()
if not wijk_model_potential.empty and "wijkcode" in wijk_model_potential.columns:
    df["wijkcode"] = df["wijkcode"].astype(str)

    duplicate_cols = [
        col for col in wijk_model_potential.columns
        if col in df.columns and col != "wijkcode"
    ]

    wijk_model_potential = wijk_model_potential.drop(columns=duplicate_cols)

    df = df.merge(
        wijk_model_potential,
        on="wijkcode",
        how="left",
    )

city_summary = get_city_summary(df)

buurt_access_df, reachable_pairs_df, amenity_weights = load_access_scenario_inputs()

# Add real wijk names to buurt access data using dashboard_data.csv
wijk_name_lookup = (
    df[["wijkcode", "wijknaam"]]
    .drop_duplicates()
    .copy()
)

wijk_name_lookup["wijkcode"] = wijk_name_lookup["wijkcode"].astype(str)
buurt_access_df["wijkcode"] = buurt_access_df["wijkcode"].astype(str)

# Remove wrong/fallback wijknaam2025 if it only contains wijkcodes
if "wijknaam2025" in buurt_access_df.columns:
    buurt_access_df = buurt_access_df.drop(columns=["wijknaam2025"])

buurt_access_df = buurt_access_df.merge(
    wijk_name_lookup.rename(columns={"wijknaam": "wijknaam2025"}),
    on="wijkcode",
    how="left",
)

buurt_access_df["wijknaam2025"] = buurt_access_df["wijknaam2025"].fillna(
    buurt_access_df["wijkcode"]
)
# Calculate baseline buurt-level access scores.
# The raw buurt input file contains reachable amenity counts, but not always
# the calculated percentile-based access scores.
buurt_access_df = calculate_access_scores(
    buurt_access_df,
    amenity_weights,
)


# Add priority labels/scores once for tables and hover labels.
priority_rows = []

for _, row in df.iterrows():
    label, score = classify_priority(row)
    priority_rows.append({
        "priority_label": label,
        "priority_score": score,
    })

df_display = pd.concat(
    [df.reset_index(drop=True), pd.DataFrame(priority_rows)],
    axis=1,
)

POLICY_DISPLAY_REPLACEMENTS = {
    "Behavioural strength despite lower access": "Behavioural strength",
}

df_display["policy_category"] = df_display["policy_category"].replace(
    POLICY_DISPLAY_REPLACEMENTS
)

POLICY_CATEGORY_ORDER = [
    "Environmental success",
    "Policy opportunity",
    "Underserved area",
    "Behavioural strength",
    "Insufficient usage data",
]

POLICY_COLOR_MAP = {
    "Environmental success": "#2ca25f",
    "Policy opportunity": "#fdae61",
    "Underserved area": "#de2d26",
    "Behavioural strength": "#3182bd",
    "Insufficient usage data": "#bdbdbd",
}

SHORT_CATEGORY_LABELS = {
    "Environmental success": "Success",
    "Policy opportunity": "Opportunity",
    "Underserved area": "Underserved",
    "Behavioural strength": "Strength",
    "Insufficient usage data": "No data",
}

SHORT_PRIORITY_LABELS = {
    "High priority: access + behaviour": "Access + behaviour",
    "High priority: behaviour/infrastructure": "Behaviour / infrastructure",
    "Learning case": "Learning case",
    "Maintain": "Maintain",
    "Low confidence": "Low confidence",
    "Review": "Review",
}

POLICY_SEVERITY_ORDER = {
    "Underserved area": 1,
    "Policy opportunity": 2,
    "Behavioural strength": 3,
    "Environmental success": 4,
    "Insufficient usage data": 5,
}

POLICY_TABLE_BG = {
    "Success": "background-color: #d9f0d3",
    "Opportunity": "background-color: #fee8c8",
    "Underserved": "background-color: #f4b6b6",
    "Strength": "background-color: #deebf7",
    "No data": "background-color: #eeeeee",
}

PLOT_CONFIG = {"displayModeBar": False}

BIKESHED_COLOR_MAP = {
    "Selected": "#08306b",
    "Reachable": "#9ecae1",
    "Other": "#d9d9d9",
}
# ============================================================
# Helper functions
# ============================================================

def format_score(value):
    if pd.isna(value):
        return "No data"
    return f"{float(value):.1f}"


def format_percentage(value):
    if pd.isna(value):
        return "No data"
    return f"{float(value):.1f}%"


def format_integer(value):
    if pd.isna(value):
        return "No data"
    return f"{int(value)}"


def get_policy_category_label(category):
    return POLICY_DISPLAY_REPLACEMENTS.get(category, category)


def get_short_category_label(category):
    display_category = get_policy_category_label(category)
    return SHORT_CATEGORY_LABELS.get(display_category, display_category)


def select_wijk(key):
    options = list(df["wijknaam"].sort_values())
    default_wijk = st.session_state.get("selected_wijk_name")

    default_index = 0
    if default_wijk in options:
        default_index = options.index(default_wijk)

    selected_wijk = st.selectbox(
        "Select wijk",
        options,
        index=default_index,
        key=key,
    )

    st.session_state["selected_wijk_name"] = selected_wijk

    selected_row = df[df["wijknaam"] == selected_wijk].iloc[0]

    return selected_wijk, selected_row


def get_wijkcode_for_wijknaam(wijknaam):
    match = df[df["wijknaam"] == wijknaam]
    if match.empty:
        return None
    return str(match.iloc[0]["wijkcode"])


def get_metric_label(metric_col):
    label_map = {
        "access_score": "Overall access score",
        "usage_score": "Active-transport usage",
        "access_usage_gap": "Access–usage gap",
        "hospital_score": "Hospital access",
        "gp_score": "GP access",
        "primary_school_score": "Primary school access",
        "secondary_school_score": "Secondary school access",
        "mbo_hbo_wo_score": "MBO/HBO/WO access",
        "supermarket_score": "Supermarket access",
    }

    return label_map.get(metric_col, metric_col)


def make_wijk_map(
    data,
    color_column,
    title,
    center_lat=51.4416,
    center_lon=5.4697,
    legend_y=0.99,
    zoom=10.5,
):
    map_df = data.copy()
    map_df["wijkcode"] = map_df["wijkcode"].astype(str)

    hover_cols = {
        "wijkcode": False,
        "access_score": ":.1f",
        "usage_score": ":.1f",
        "access_usage_gap": ":.1f",
        "policy_category": True,
    }

    if "priority_label" in map_df.columns:
        hover_cols["priority_label"] = True

    map_kwargs = {}

    if color_column == "policy_category":
        map_kwargs = {
            "category_orders": {"policy_category": POLICY_CATEGORY_ORDER},
            "color_discrete_map": POLICY_COLOR_MAP,
        }

    fig = px.choropleth_mapbox(
        map_df,
        geojson=geojson,
        locations="wijkcode",
        featureidkey="properties.wijkcode",
        color=color_column,
        hover_name="wijknaam",
        hover_data=hover_cols,
        mapbox_style="carto-positron",
        center={"lat": center_lat, "lon": center_lon},
        zoom=zoom,
        opacity=0.72,
        title=None,
        **map_kwargs,
    )

    fig.update_layout(
        height=530,
        margin={"r": 0, "t": 95, "l": 0, "b": 0},
        legend=dict(
            orientation="h",
            yanchor="top",
            y=1.16,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.98)",
            bordercolor="black",
            borderwidth=1,
            font=dict(size=12, color="black"),
            title=dict(text="", font=dict(color="black")),
        ),
        legend_title_text=None,
    )
    if color_column != "policy_category":
        fig.update_layout(
            coloraxis_colorbar=dict(title=get_metric_label(color_column))
        )

    return fig


def make_access_usage_scatter(data):
    plot_df = data.dropna(subset=["usage_score"]).copy()

    fig = px.scatter(
        plot_df,
        x="access_score",
        y="usage_score",
        color="policy_category",
        hover_name="wijknaam",
        size="total_amenity_trips" if "total_amenity_trips" in plot_df.columns else None,
        labels={
            "access_score": "10-minute cycling access score",
            "usage_score": "Local active transport usage (%)",
            "policy_category": "Policy category",
        },
        title="Access versus local active mobility usage",
        category_orders={"policy_category": POLICY_CATEGORY_ORDER},
        color_discrete_map=POLICY_COLOR_MAP,
    )

    fig.add_vline(x=plot_df["access_score"].median(), line_dash="dash")
    fig.add_hline(y=plot_df["usage_score"].median(), line_dash="dash")

    fig.update_layout(
        height=520,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )

    return fig


def make_amenity_bar(data, selected_amenity_label):
    selected_amenity_col = AMENITY_COLUMNS[selected_amenity_label]

    fig = px.bar(
        data.sort_values(selected_amenity_col),
        x="wijknaam",
        y=selected_amenity_col,
        color="policy_category",
        labels={
            "wijknaam": "Wijk",
            selected_amenity_col: selected_amenity_label,
            "policy_category": "Policy category",
        },
        title=f"{selected_amenity_label} access by wijk",
        category_orders={"policy_category": POLICY_CATEGORY_ORDER},
        color_discrete_map=POLICY_COLOR_MAP,
    )

    fig.update_layout(
        xaxis_tickangle=-45,
        height=500,
        legend_title_text="Policy category",
    )

    fig.update_yaxes(range=[0, 100])

    return fig


def make_spatial_metric_bar(data, metric_col):
    label_map = {
        "access_score": "Access score",
        "usage_score": "Usage score (%)",
        "access_usage_gap": "Access–usage gap",
        "hospital_score": "Hospital access",
        "gp_score": "GP access",
        "primary_school_score": "Primary school access",
        "secondary_school_score": "Secondary school access",
        "mbo_hbo_wo_score": "MBO/HBO/WO access",
        "supermarket_score": "Supermarket access",
    }

    metric_label = label_map.get(metric_col, metric_col)

    plot_df = data[["wijknaam", metric_col, "policy_category"]].copy()
    plot_df = plot_df.dropna(subset=[metric_col])
    plot_df["category_order"] = plot_df["policy_category"].map(
        POLICY_SEVERITY_ORDER
    ).fillna(99)

    plot_df = plot_df.sort_values(
        ["category_order", metric_col],
        ascending=[True, True],
    )

    fig = px.bar(
        plot_df,
        x="wijknaam",
        y=metric_col,
        color="policy_category",
        labels={
            "wijknaam": "Wijk",
            metric_col: metric_label,
            "policy_category": "Policy category",
        },
        title=f"Wijk comparison — {metric_label}",
        category_orders={
            "policy_category": POLICY_CATEGORY_ORDER,
            "wijknaam": plot_df["wijknaam"].tolist(),
        },
        color_discrete_map=POLICY_COLOR_MAP,
    )

    fig.update_layout(
        xaxis_tickangle=-45,
        height=500,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        legend_title_text="Policy category",
    )

    if metric_col != "access_usage_gap":
        fig.update_yaxes(range=[0, 100])

    return fig


def make_policy_priority_table(data):
    table = data.copy()
    table["category_order"] = table["policy_category"].map(
        POLICY_SEVERITY_ORDER
    ).fillna(99)

    table = table.sort_values(
        ["category_order", "priority_score", "access_usage_gap"],
        ascending=[True, False, False],
    ).copy()

    table["Category"] = table["policy_category"].map(
        SHORT_CATEGORY_LABELS
    ).fillna(table["policy_category"])

    table["Priority"] = table["priority_label"].map(
        SHORT_PRIORITY_LABELS
    ).fillna(table["priority_label"])

    table = table.rename(columns={
        "wijknaam": "Wijk",
        "access_score": "Access",
        "usage_score": "Usage",
        "access_usage_gap": "Gap",
    })

    keep_cols = [
        "Wijk",
        "Category",
        "Access",
        "Usage",
        "Gap",
        "Priority",
    ]

    table = table[keep_cols].copy()

    for col in ["Access", "Usage", "Gap"]:
        table[col] = pd.to_numeric(table[col], errors="coerce").round(1)

    return table


def style_policy_priority_table(table):
    def style_row(row):
        category = row.get("Category")
        category_style = POLICY_TABLE_BG.get(category, "")

        return [
            "",
            category_style + "; font-weight: 600" if category_style else "",
            "",
            "",
            "",
            "",
        ]

    styled = table.style.apply(style_row, axis=1).format({
        "Access": "{:.1f}",
        "Usage": "{:.1f}",
        "Gap": "{:.1f}",
    })

    return styled


def make_amenity_profile(row, wijknaam):
    audit_df = get_amenity_audit(row)

    fig = px.bar(
        audit_df,
        x="Amenity",
        y="Score",
        title=f"Amenity profile — {wijknaam}",
    )

    fig.update_yaxes(range=[0, 100])
    fig.update_layout(height=360)

    return fig


def build_agent_scenario_context(row, scenario_result=None):
    scenario_result = scenario_result or {}

    return {
        "baseline_access": scenario_result.get("baseline_access", row.get("access_score")),
        "baseline_usage": scenario_result.get("observed_share", row.get("usage_score")),
        "scenario_access": scenario_result.get("scenario_access"),
        "scenario_usage": scenario_result.get("scenario_predicted_share"),
        "predicted_change": scenario_result.get("predicted_change_pp"),
        "interpretation": scenario_result.get(
            "interpretation",
            "No scenario selected; use wijk diagnosis only.",
        ),
    }


def show_metric_table(title, items):
    table = pd.DataFrame(items, columns=["Indicator", "Value"])

    st.markdown(f"**{title}**")
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
    )


def format_optional_number(value, decimals=1, suffix=""):
    if pd.isna(value):
        return "No data"

    try:
        return f"{float(value):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return value


def format_share(value):
    """Format model shares that may be stored as fractions or percentages."""
    if pd.isna(value):
        return "No data"

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return value

    if abs(numeric_value) <= 1:
        numeric_value *= 100

    return f"{numeric_value:.1f}%"


def get_recommended_focus(row):
    """Return a concise, policy-facing intervention focus for the selected wijk."""
    category = get_policy_category_label(row.get("policy_category", "Unknown"))

    focus_map = {
        "Underserved area": "Access + routes",
        "Policy opportunity": "Behaviour / infrastructure",
        "Behavioural strength": "Learn / protect",
        "Environmental success": "Maintain / benchmark",
        "Insufficient usage data": "Collect evidence",
    }

    return focus_map.get(category, "Review")


def get_amenity_summary(row):
    audit = get_amenity_audit(row).copy()
    audit["Score"] = pd.to_numeric(audit["Score"], errors="coerce")
    audit = audit.dropna(subset=["Score"])

    if audit.empty:
        return {
            "weakest_amenity": "No data",
            "weakest_score": None,
            "strongest_amenity": "No data",
            "strongest_score": None,
            "imbalance": None,
            "audit": audit,
        }

    weakest = audit.loc[audit["Score"].idxmin()]
    strongest = audit.loc[audit["Score"].idxmax()]

    return {
        "weakest_amenity": weakest["Amenity"],
        "weakest_score": float(weakest["Score"]),
        "strongest_amenity": strongest["Amenity"],
        "strongest_score": float(strongest["Score"]),
        "imbalance": float(strongest["Score"] - weakest["Score"]),
        "audit": audit,
    }


def make_selected_wijk_scatter(data, selected_wijk):
    plot_df = data.dropna(subset=["usage_score", "access_score"]).copy()

    fig = px.scatter(
        plot_df,
        x="access_score",
        y="usage_score",
        color="policy_category",
        hover_name="wijknaam",
        size="total_amenity_trips" if "total_amenity_trips" in plot_df.columns else None,
        labels={
            "access_score": "10-minute cycling access score",
            "usage_score": "Local active transport usage (%)",
            "policy_category": "Policy category",
        },
        title=f"Access–usage position — {selected_wijk}",
        category_orders={"policy_category": POLICY_CATEGORY_ORDER},
        color_discrete_map=POLICY_COLOR_MAP,
    )

    fig.add_vline(x=plot_df["access_score"].median(), line_dash="dash")
    fig.add_hline(y=plot_df["usage_score"].median(), line_dash="dash")

    selected = plot_df[plot_df["wijknaam"] == selected_wijk]

    if not selected.empty:
        fig.add_scatter(
            x=selected["access_score"],
            y=selected["usage_score"],
            mode="markers+text",
            text=selected["wijknaam"],
            textposition="top center",
            marker=dict(
                size=18,
                color="black",
                symbol="circle-open",
                line=dict(width=4, color="black"),
            ),
            name="Selected wijk",
            showlegend=True,
        )

    fig.update_layout(
        height=430,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )

    return fig


def make_wijk_diagnosis_text(row, diagnosis):
    category = row.get("policy_category", "Unknown")

    if category == "Policy opportunity":
        classification_reason = (
            "This wijk combines relatively high access with relatively low active-transport usage. "
            "This means that adding amenities is probably not the first policy lever; the main question is why existing access is not converted into active mobility."
        )
    elif category == "Underserved area":
        classification_reason = (
            "This wijk combines relatively low access with relatively low active-transport usage. "
            "This creates a stronger case for access-side interventions, especially when the weakest amenity is linked to daily trips."
        )
    elif category == "Behavioural strength":
        classification_reason = (
            "This wijk has relatively strong usage despite weaker measured access. "
            "The policy value is to understand and protect the local conditions that already support active mobility."
        )
    elif category == "Environmental success":
        classification_reason = (
            "This wijk combines relatively strong access with relatively strong active-transport usage. "
            "It should mainly be treated as a benchmark and maintenance case."
        )
    elif category == "Insufficient usage data":
        classification_reason = (
            "This wijk has insufficient ODiN usage data for a strong behavioural conclusion. "
            "Use the access indicators for screening, but avoid strong claims about observed usage."
        )
    else:
        classification_reason = "Review the access, usage, and data quality indicators before drawing a policy conclusion."

    return {
        "classification_reason": classification_reason,
        "diagnosis": diagnosis.get("diagnosis", "No diagnosis available."),
        "policy_logic": diagnosis.get("policy_logic", "No policy logic available."),
        "best_action": diagnosis.get("best_action", "No first action available."),
    }


def get_existing_metric_items(row, metric_map, percentage_cols=None):
    percentage_cols = percentage_cols or set()
    items = []

    for col, label in metric_map.items():
        if col in row.index:
            value = row.get(col)

            if col in percentage_cols:
                display_value = format_share(value)
            elif isinstance(value, (int, float)) and not pd.isna(value):
                display_value = f"{float(value):.1f}"
            elif pd.isna(value):
                display_value = "No data"
            else:
                display_value = value

            items.append([label, display_value])

    return items


def show_text_card(title, value, caption=None):
    """Display a compact text card without Streamlit metric truncation.

    This is used for longer labels such as Secondary school or Maintain / benchmark,
    where st.metric may cut the text off in narrow columns.
    """
    st.markdown(f"**{title}**")
    st.markdown(
        f"<div style='font-size: 2.0rem; line-height: 1.15; font-weight: 500; margin-top: -0.4rem;'>{value}</div>",
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


# Report-consistent demographic indicators used in Section 4.2.3 and Figure 4.4.
# These are the variables that explain why access does not always translate into active mobility:
# car ownership, housing typology, density, and urbanisation.
CONTEXT_METRICS = [
    {
        "key": "population",
        "label": "Population",
        "candidates": ["population", "a_inw"],
        "type": "integer",
        "unit": "residents",
    },
    {
        "key": "car_ownership",
        "label": "Car ownership",
        "candidates": ["car_ownership", "cars_per_household", "g_auto_hh", "g_aut_hh"],
        "type": "cars_per_household",
        "unit": "cars / household",
    },
    {
        "key": "owner_occupied_share",
        "label": "Owner-occupied homes",
        "candidates": ["owner_occupied_share", "p_koopw"],
        "type": "share",
        "unit": "%",
    },
    {
        "key": "single_family_home_share",
        "label": "Single-family homes",
        "candidates": ["single_family_home_share", "p_1gezw"],
        "type": "share",
        "unit": "%",
    },
    {
        "key": "population_density",
        "label": "Population density",
        "candidates": ["population_density", "bev_dich"],
        "type": "density",
        "unit": "residents / km²",
    },
    {
        "key": "urbanisation_degree",
        "label": "Urbanisation degree",
        "candidates": ["urbanisation_degree", "ste_oad"],
        "type": "urbanisation",
        "unit": "addresses / km²",
    },
    {
        "key": "avg_household_size",
        "label": "Average household size",
        "candidates": ["avg_household_size", "g_hhgro"],
        "type": "household_size",
        "unit": "persons / household",
    },
]


def find_first_existing_column(columns, candidates):
    for col in candidates:
        if col in columns:
            return col
    return None


def normalize_context_value(value, value_type):
    if pd.isna(value):
        return None

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return value

    if value_type == "share":
        # Shares may be stored either as 0.48 or 48.0. Display as 48.0%.
        if abs(numeric_value) <= 1:
            numeric_value *= 100
        return numeric_value

    if value_type == "cars_per_household":
        # The report uses cars per household, e.g. 0.6, 0.9, 1.2.
        # Some exports may accidentally store this as 78.4 instead of 0.784.
        # Convert obviously percentage-like values back to cars per household.
        if numeric_value > 10:
            numeric_value /= 100
        return numeric_value

    return numeric_value


def format_context_value(value, value_type):
    normalized = normalize_context_value(value, value_type)

    if normalized is None or pd.isna(normalized):
        return "No data"

    if not isinstance(normalized, (int, float)):
        return str(normalized)

    if value_type == "integer":
        return f"{normalized:,.0f} residents"

    if value_type == "density":
        return f"{normalized:,.0f} residents / km²"

    if value_type == "urbanisation":
        return f"{normalized:,.0f} addresses / km²"

    if value_type == "share":
        return f"{normalized:.1f}%"

    if value_type == "cars_per_household":
        return f"{normalized:.1f} cars / household"

    if value_type == "household_size":
        return f"{normalized:.1f} persons / household"

    return f"{normalized:.1f}"


def format_context_difference(diff, value_type):
    if diff is None or pd.isna(diff):
        return "No data"

    if value_type == "integer":
        return f"{diff:+,.0f} residents"

    if value_type == "density":
        return f"{diff:+,.0f} residents / km²"

    if value_type == "urbanisation":
        return f"{diff:+,.0f} addresses / km²"

    if value_type == "share":
        return f"{diff:+.1f} pp"

    if value_type == "cars_per_household":
        return f"{diff:+.1f} cars / household"

    if value_type == "household_size":
        return f"{diff:+.1f} persons / household"

    return f"{diff:+.1f}"


def compare_level(value, city_average, value_type, threshold=None):
    value_norm = normalize_context_value(value, value_type)
    city_norm = normalize_context_value(city_average, value_type)

    if value_norm is None or city_norm is None or pd.isna(value_norm) or pd.isna(city_norm):
        return "No data"

    diff = value_norm - city_norm

    if threshold is None:
        if value_type in {"share", "density", "urbanisation"}:
            threshold = 5
        elif value_type == "cars_per_household":
            threshold = 0.1
        elif value_type == "household_size":
            threshold = 0.1
        else:
            threshold = 0

    if abs(diff) <= threshold:
        return "Close to city average"
    if diff > 0:
        return "Above city average"
    return "Below city average"


def make_context_interpretation(label, value, city_average, value_type):
    level = compare_level(value, city_average, value_type)

    if level == "No data":
        return "No interpretation available."

    if label == "Car ownership":
        if level == "Above city average":
            return "Higher car availability may reduce the relative attractiveness of walking and cycling."
        if level == "Below city average":
            return "Lower car availability may support active mobility as a more natural travel option."
        return "Car availability is close to the Eindhoven average."

    if label == "Owner-occupied homes":
        if level == "Above city average":
            return "A higher owner-occupied share often fits a more settled, suburban residential profile."
        if level == "Below city average":
            return "A lower owner-occupied share often fits a more urban or rental-oriented residential profile."
        return "The owner-occupied housing share is close to the city average."

    if label == "Single-family homes":
        if level == "Above city average":
            return "A higher single-family share suggests a more suburban built form, where car use can remain attractive."
        if level == "Below city average":
            return "A lower single-family share suggests a denser urban form that can support active mobility."
        return "The housing typology is close to the city average."

    if label == "Population density":
        if level == "Above city average":
            return "Higher density usually supports shorter trips and stronger active-mobility conditions."
        if level == "Below city average":
            return "Lower density may weaken active mobility by increasing trip lengths and car convenience."
        return "Density is close to the city average."

    if label == "Urbanisation degree":
        if level == "Above city average":
            return "A higher urbanisation degree indicates a more urban environment, which can support walking and cycling."
        if level == "Below city average":
            return "A lower urbanisation degree can indicate a more peripheral or less compact environment."
        return "Urbanisation degree is close to the city average."

    return level


def build_context_comparison_table(row, full_df):
    """Build a compact comparison table against the Eindhoven average.

    The detailed interpretation is shown separately as one overall context conclusion,
    because a wide interpretation column makes the table hard to read.
    """
    rows = []

    for metric in CONTEXT_METRICS:
        col = find_first_existing_column(row.index, metric["candidates"])
        if col is None or col not in full_df.columns:
            continue

        value = row.get(col)
        value_norm = normalize_context_value(value, metric["type"])

        city_values = full_df[col].apply(lambda x: normalize_context_value(x, metric["type"]))
        city_average = pd.to_numeric(city_values, errors="coerce").mean()

        diff = None
        if value_norm is not None and not pd.isna(value_norm) and not pd.isna(city_average):
            diff = value_norm - city_average

        rows.append({
            "Indicator": metric["label"],
            "Selected wijk": format_context_value(value, metric["type"]),
            "Eindhoven average": format_context_value(city_average, metric["type"]),
            "Difference": format_context_difference(diff, metric["type"]),
        })

    return pd.DataFrame(rows)

def build_context_cards(row, full_df):
    preferred_keys = [
        "car_ownership",
        "owner_occupied_share",
        "single_family_home_share",
        "population_density",
    ]

    cards = []

    for key in preferred_keys:
        metric = next((m for m in CONTEXT_METRICS if m["key"] == key), None)
        if metric is None:
            continue

        col = find_first_existing_column(row.index, metric["candidates"])
        if col is None or col not in full_df.columns:
            continue

        value = row.get(col)
        city_values = full_df[col].apply(lambda x: normalize_context_value(x, metric["type"]))
        city_average = pd.to_numeric(city_values, errors="coerce").mean()

        cards.append({
            "label": metric["label"],
            "value": format_context_value(value, metric["type"]),
            "city_average": format_context_value(city_average, metric["type"]),
        })

    return cards


def get_context_metric_value(row, full_df, metric_key):
    metric = next((m for m in CONTEXT_METRICS if m["key"] == metric_key), None)
    if metric is None:
        return None, None, None

    col = find_first_existing_column(row.index, metric["candidates"])
    if col is None or col not in full_df.columns:
        return None, None, metric

    value = normalize_context_value(row.get(col), metric["type"])
    city_values = full_df[col].apply(lambda x: normalize_context_value(x, metric["type"]))
    city_average = pd.to_numeric(city_values, errors="coerce").mean()

    return value, city_average, metric


def make_overall_context_interpretation(row, full_df):
    """Create one policy-facing conclusion from the socio-spatial indicators."""
    car, car_avg, _ = get_context_metric_value(row, full_df, "car_ownership")
    single, single_avg, _ = get_context_metric_value(row, full_df, "single_family_home_share")
    owner, owner_avg, _ = get_context_metric_value(row, full_df, "owner_occupied_share")
    density, density_avg, _ = get_context_metric_value(row, full_df, "population_density")
    urban, urban_avg, _ = get_context_metric_value(row, full_df, "urbanisation_degree")

    car_high = car is not None and car_avg is not None and car > car_avg + 0.1
    car_low = car is not None and car_avg is not None and car < car_avg - 0.1
    single_high = single is not None and single_avg is not None and single > single_avg + 5
    single_low = single is not None and single_avg is not None and single < single_avg - 5
    owner_high = owner is not None and owner_avg is not None and owner > owner_avg + 5
    density_high = density is not None and density_avg is not None and density > density_avg + 500
    density_low = density is not None and density_avg is not None and density < density_avg - 500
    urban_high = urban is not None and urban_avg is not None and urban > urban_avg + 250
    urban_low = urban is not None and urban_avg is not None and urban < urban_avg - 250

    if car_high and (single_high or owner_high) and (density_low or urban_low):
        return (
            "This wijk has a relatively suburban and car-oriented profile compared with Eindhoven average: "
            "car availability and suburban housing indicators are higher, while density or urbanisation is lower. "
            "This may help explain why good access does not automatically translate into active-transport usage."
        )

    if car_low and single_low and (density_high or urban_high):
        return (
            "This wijk has a dense urban profile compared with Eindhoven average: car ownership and single-family housing are lower, "
            "while density or urbanisation is higher. This profile generally supports shorter trips and stronger active-mobility conditions."
        )

    if car_high or single_high or owner_high:
        return (
            "This wijk shows some car-oriented or suburban characteristics compared with Eindhoven average. "
            "These conditions can make car use attractive even when amenities are reachable by bike."
        )

    if density_high or urban_high:
        return (
            "This wijk shows a relatively urban profile compared with Eindhoven average. "
            "Higher density or urbanisation can support active mobility by keeping trips shorter and destinations closer together."
        )

    return (
        "This wijk is close to the Eindhoven average on the main socio-spatial indicators. "
        "The demographic context alone does not point to a strong suburban or dense-urban explanation."
    )


def build_context_interpretation_table(row, full_df):
    """Optional detailed interpretation table for an expander."""
    rows = []
    for metric in CONTEXT_METRICS:
        col = find_first_existing_column(row.index, metric["candidates"])
        if col is None or col not in full_df.columns:
            continue

        value = row.get(col)
        city_values = full_df[col].apply(lambda x: normalize_context_value(x, metric["type"]))
        city_average = pd.to_numeric(city_values, errors="coerce").mean()

        rows.append({
            "Indicator": metric["label"],
            "Interpretation": make_context_interpretation(
                metric["label"],
                value,
                city_average,
                metric["type"],
            ),
        })
    return pd.DataFrame(rows)


def format_model_metric_value(col, value):
    if pd.isna(value):
        return "No data"

    if col == "n_model_trips":
        return f"{float(value):,.0f} trips"

    if col in {"observed_active_share", "predicted_active_share"}:
        return format_share(value)

    if col == "prediction_gap":
        try:
            gap = float(value)
            if abs(gap) <= 1:
                gap *= 100
            return f"{gap:+.1f} pp"
        except (TypeError, ValueError):
            return value

    if col in {"avg_trip_distance_km", "median_trip_distance_km"}:
        return f"{float(value):.1f} km"

    return format_optional_number(value)


def build_model_signal_items(row):
    metric_map = {
        "n_model_trips": "Model trips",
        "observed_active_share": "Observed active share",
        "predicted_active_share": "Predicted active share",
        "prediction_gap": "Prediction gap",
        "avg_trip_distance_km": "Average trip distance",
        "median_trip_distance_km": "Median trip distance",
    }

    items = []

    for col, label in metric_map.items():
        if col in row.index:
            items.append([label, format_model_metric_value(col, row.get(col))])

    return items

def get_model_signal_interpretation(row):
    if "prediction_gap" not in row.index or pd.isna(row.get("prediction_gap")):
        return (
            "No wijk-level model-potential export was found for this wijk yet. "
            "When `wijk_model_potential.csv` is added, this section can show observed active share, predicted active share, prediction gap, and trip-distance indicators."
        )

    gap = float(row.get("prediction_gap"))

    # Gaps may be stored as fractions. Convert threshold accordingly.
    gap_pp = gap * 100 if abs(gap) <= 1 else gap

    if gap_pp >= 5:
        return (
            "The model predicts more active mobility than is observed. "
            "This suggests unrealised behavioural potential: the wijk may benefit from interventions that reduce barriers such as route comfort, safety, parking, or car dependency."
        )

    if gap_pp <= -5:
        return (
            "Observed active mobility is higher than the model would expect. "
            "This suggests the wijk performs better than its trip and socio-spatial profile predicts, making it useful as a learning case."
        )

    return (
        "Observed active mobility is close to the model expectation. "
        "The wijk performs roughly as expected based on the trip and socio-spatial information used by the model, "
        "so the model does not indicate a strong hidden behavioural gap."
    )



# ============================================================
# 10-minute bike-shed helper functions
# ============================================================

def get_geojson_property_key(geojson_obj, candidate_keys):
    if not geojson_obj or not geojson_obj.get("features"):
        return None

    properties = geojson_obj["features"][0].get("properties", {})

    for key in candidate_keys:
        if key in properties:
            return f"properties.{key}"

    lower_lookup = {str(k).lower(): k for k in properties.keys()}
    for key in candidate_keys:
        if key.lower() in lower_lookup:
            return f"properties.{lower_lookup[key.lower()]}"

    return None


def get_reachable_buurtcodes(origin_buurtcode):
    origin = str(origin_buurtcode)

    reachable = reachable_pairs_df.loc[
        reachable_pairs_df["origin_buurtcode"].astype(str) == origin,
        "destination_buurtcode",
    ].astype(str).unique().tolist()

    if origin not in reachable:
        reachable.append(origin)

    return sorted(reachable)


def build_bikeshed_amenity_table(origin_buurtcode):
    selected_row = buurt_access_df[
        buurt_access_df["buurtcode"].astype(str) == str(origin_buurtcode)
    ]

    if selected_row.empty:
        return pd.DataFrame()

    selected_row = selected_row.iloc[0]
    rows = []

    for cat in ALL_CATEGORIES:
        rows.append({
            "Amenity": AMENITY_LABELS[cat],
            "In selected buurt": int(selected_row.get(f"{cat}_in_buurt", 0)),
            "Reachable within 10 min": int(selected_row.get(f"{cat}_reachable", 0)),
            "Access score": round(float(selected_row.get(f"{cat}_score", 0)), 1)
            if pd.notna(selected_row.get(f"{cat}_score", None)) else None,
        })

    return pd.DataFrame(rows)


def build_reachable_buurten_table(origin_buurtcode):
    reachable_codes = get_reachable_buurtcodes(origin_buurtcode)

    table = buurt_access_df[
        buurt_access_df["buurtcode"].astype(str).isin(reachable_codes)
    ].copy()

    display_cols = [
        "wijknaam2025",
        "buurtnaam",
        "population",
        "total_amenities_in_buurt",
        "total_amenities_reachable",
        "access_score",
    ]

    existing_cols = [col for col in display_cols if col in table.columns]
    table = table[existing_cols].copy()

    rename_map = {
        "wijknaam2025": "Wijk",
        "buurtnaam": "Buurt",
        "population": "Population",
        "total_amenities_in_buurt": "Amenities in buurt",
        "total_amenities_reachable": "Reachable amenities",
        "access_score": "Access score",
    }

    table = table.rename(columns=rename_map)

    if "Access score" in table.columns:
        table["Access score"] = pd.to_numeric(table["Access score"], errors="coerce").round(1)

    return table.sort_values([col for col in ["Wijk", "Buurt"] if col in table.columns])


def make_bikeshed_map(selected_buurtcode, selected_wijkcode):
    if buurt_geojson is None:
        return None

    feature_key = get_geojson_property_key(
        buurt_geojson,
        ["buurtcode", "buurt_code", "bu_code", "BU_CODE", "code"],
    )

    if feature_key is None:
        return None

    reachable_codes = set(get_reachable_buurtcodes(selected_buurtcode))
    selected_buurtcode = str(selected_buurtcode)
    selected_wijkcode = str(selected_wijkcode)

    map_df = buurt_access_df.copy()
    map_df["buurtcode"] = map_df["buurtcode"].astype(str)
    map_df["wijkcode"] = map_df["wijkcode"].astype(str)
    


    def classify_status(row):
        if row["buurtcode"] == selected_buurtcode:
            return "Selected"
        if row["buurtcode"] in reachable_codes:
            return "Reachable"
        return "Other"

    map_df["bike_shed_status"] = map_df.apply(classify_status, axis=1)

    # Only include hover fields that are actually present in the exported buurt data.
    # Some exports contain only physical and reachable amenity counts, not buurt-level
    # percentile access scores. Passing a missing column to Plotly causes a ValueError.
    hover_data = {
        "buurtcode": False,
        "wijkcode": False,
    }

    optional_hover_fields = {
        "wijknaam2025": True,
        "total_amenities_in_buurt": True,
        "total_amenities_reachable": True,
        "access_score": ":.1f",
    }

    for col, setting in optional_hover_fields.items():
        if col in map_df.columns:
            hover_data[col] = setting

    fig = px.choropleth_mapbox(
        map_df,
        geojson=buurt_geojson,
        locations="buurtcode",
        featureidkey=feature_key,
        color="bike_shed_status",
        hover_name="buurtnaam",
        hover_data=hover_data,
        category_orders={
            "bike_shed_status": [
                "Selected",
                "Reachable",
                "Other",
            ]
        },
        color_discrete_map=BIKESHED_COLOR_MAP,
        mapbox_style="carto-positron",
        center={"lat": 51.4416, "lon": 5.4697},
        zoom=10.8,
        opacity=0.75,
        title=None,
    )

    fig.update_layout(
        height=500,
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        showlegend=False,
    )
    return fig


def make_bikeshed_summary(origin_buurtcode):
    selected = buurt_access_df[
        buurt_access_df["buurtcode"].astype(str) == str(origin_buurtcode)
    ]

    if selected.empty:
        return None

    selected = selected.iloc[0]
    reachable_codes = get_reachable_buurtcodes(origin_buurtcode)

    return {
        "selected_buurt": selected.get("buurtnaam", origin_buurtcode),
        "reachable_buurten": len(reachable_codes),
        "reachable_amenities": selected.get("total_amenities_reachable", 0),
        "bike_shed_access_score": selected.get("access_score", None),
    }


def find_duplicate_interventions(interventions):
    if not interventions:
        return pd.DataFrame()

    table = pd.DataFrame(interventions)
    if table.empty:
        return pd.DataFrame()

    grouped = (
        table.groupby(["wijkcode", "buurtcode", "amenity"], as_index=False)
        .agg(n_rows=("n_added", "count"), total_added=("n_added", "sum"))
    )

    duplicates = grouped[grouped["n_rows"] > 1].copy()
    if duplicates.empty:
        return pd.DataFrame()

    lookup = buurt_access_df[["wijkcode", "wijknaam2025", "buurtcode", "buurtnaam"]].drop_duplicates().copy()
    duplicates = duplicates.merge(lookup, on=["wijkcode", "buurtcode"], how="left")
    duplicates["Amenity"] = duplicates["amenity"].map(AMENITY_LABELS)

    return duplicates.rename(columns={
        "wijknaam2025": "Wijk",
        "buurtnaam": "Buurt",
        "n_rows": "Duplicate rows",
        "total_added": "Total number added",
    })[["Wijk", "Buurt", "Amenity", "Duplicate rows", "Total number added"]]


def build_scenario_policy_interpretation(impact, intervention_table, after_wijk_scores_display):
    affected_wijken = impact.get("affected_wijken", 0)
    affected_buurten = impact.get("affected_buurten", 0)
    used_amenities = ", ".join(impact.get("used_amenities", [])) or "selected amenities"

    improved = after_wijk_scores_display.copy()
    if "Access change" in improved.columns:
        improved["Access change"] = pd.to_numeric(improved["Access change"], errors="coerce").fillna(0)
        improved = improved[improved["Access change"] > 0]

    main_wijken = []
    if "Wijk" in improved.columns:
        main_wijken = improved.sort_values("Access change", ascending=False)["Wijk"].head(3).tolist()

    if main_wijken:
        main_wijk_text = ", ".join(main_wijken)
    else:
        main_wijk_text = "the affected wijken"

    return {
        "Access effect": (
            f"The scenario improves {used_amenities} access conditions in {affected_wijken} wijken and {affected_buurten} reachable buurten. "
            f"The largest wijk-level access effects are concentrated in {main_wijk_text}."
        ),
        "Usage implication": (
            "A direct increase in active-transport usage is not treated as a causal prediction here. "
            "The earlier Eindhoven analysis showed that accessibility alone does not reliably explain usage, so this scenario should be interpreted as an access-side effect."
        ),
        "Recommended follow-up": (
            "Check whether the affected wijken are classified as Underserved or Policy opportunity. "
            "Access investments are most defensible in underserved areas; policy-opportunity wijken usually require behavioural, infrastructure, or car-dependency measures as well."
        ),
    }

# ============================================================
# Scenario helper functions
# ============================================================

def clean_scenario_numeric_columns(
    table,
    cols=("Before", "After", "Change"),
    decimals=2,
):
    table = table.copy()

    for col in cols:
        if col in table.columns:
            table[col] = pd.to_numeric(table[col], errors="coerce").round(decimals)

    return table


def format_scenario_table(df):
    display_df = df.copy()

    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            display_df[col] = display_df[col].round(2)

    return display_df


def build_after_wijk_scores_table(after_wijk_df):
    table = after_wijk_df.copy()

    display_cols = [
        "wijknaam2025",
        "population",
        "total_amenities_in_wijk",
        "access_score",
        "access_change",
    ]

    rename_map = {
        "wijknaam2025": "Wijk",
        "population": "Population",
        "total_amenities_in_wijk": "Total amenities in wijk",
        "access_score": "Wijk access score",
        "access_change": "Access change",
    }

    for cat in ALL_CATEGORIES:
        label = AMENITY_LABELS[cat]

        display_cols += [
            f"{cat}_total",
            f"{cat}_score",
            f"{cat}_score_change",
        ]

        rename_map[f"{cat}_total"] = f"{label} total"
        rename_map[f"{cat}_score"] = f"{label} access score"
        rename_map[f"{cat}_score_change"] = f"{label} change"

    existing_cols = [
        col for col in display_cols
        if col in table.columns
    ]

    display = table[existing_cols].copy()
    display = display.rename(columns=rename_map)

    if "Access change" in display.columns:
        display["Access change"] = pd.to_numeric(
            display["Access change"],
            errors="coerce",
        ).fillna(0)

        display = display.sort_values(
            "Access change",
            ascending=False,
        )

    return format_scenario_table(display)


def build_affected_wijk_cards_table(after_wijk_scores_display):
    required_cols = [
        "Wijk",
        "Wijk access score",
        "Access change",
    ]

    if not all(col in after_wijk_scores_display.columns for col in required_cols):
        return pd.DataFrame()

    table = after_wijk_scores_display[required_cols].copy()

    table["Access change"] = pd.to_numeric(
        table["Access change"],
        errors="coerce",
    ).fillna(0)

    table = table[
        table["Access change"].abs() > 0.0001
    ].copy()

    table = table.sort_values(
        "Access change",
        ascending=False,
    )

    return table


def build_buurt_details_table(after_buurt_df):
    table = after_buurt_df.copy()

    display_cols = [
        "wijknaam2025",
        "buurtnaam",
        "population",
        "total_amenities_in_buurt",
        "total_amenities_reachable",
        "access_score",
    ]

    rename_map = {
        "wijknaam2025": "Wijk",
        "buurtnaam": "Buurt",
        "population": "Population",
        "total_amenities_in_buurt": "Total amenities in buurt",
        "total_amenities_reachable": "Total reachable amenities in buurt",
        "access_score": "Buurt access score",
    }

    for cat in ALL_CATEGORIES:
        label = AMENITY_LABELS[cat]

        display_cols += [
            f"{cat}_in_buurt",
            f"{cat}_reachable",
            f"{cat}_score",
        ]

        rename_map[f"{cat}_in_buurt"] = f"{label} total"
        rename_map[f"{cat}_reachable"] = f"{label} reachable"
        rename_map[f"{cat}_score"] = f"{label} access score"

    existing_cols = [
        col for col in display_cols
        if col in table.columns
    ]

    display = table[existing_cols].copy()
    display = display.rename(columns=rename_map)

    sort_cols = [
        col for col in ["Wijk", "Buurt"]
        if col in display.columns
    ]

    if sort_cols:
        display = display.sort_values(sort_cols)

    return format_scenario_table(display)


# ============================================================
# AI assistant helper functions
# ============================================================

def show_access_scenario_ai_assistant():
    """Show a context-aware AI assistant for the Access scenario subtab only."""
    st.markdown("---")
    st.subheader("AI assistant — Access scenario")

    if "latest_access_scenario_context" not in st.session_state:
        st.info(
            "Run an access scenario first. After running a scenario, the assistant can explain "
            "the access changes, affected wijken, affected buurten, and policy implications."
        )
        return

    scenario_context = st.session_state["latest_access_scenario_context"]

    st.caption(
        "This assistant uses the latest access scenario from this subtab. "
        "It explains access effects only and does not make causal usage predictions."
    )

    suggested_question = st.selectbox(
        "Suggested questions",
        [
            "Write my own question",
            "What does this access scenario change?",
            "Which wijken benefit most from this scenario?",
            "Is this a good access-side intervention?",
            "Why should we not interpret this as a direct usage improvement?",
            "What should policymakers check next?",
        ],
        key="access_ai_suggested_question",
    )

    if suggested_question == "Write my own question":
        user_question = st.text_area(
            "Ask a question about the latest access scenario",
            placeholder=(
                "For example: Which wijk benefits most, and what is the main limitation "
                "of this scenario?"
            ),
            height=90,
            key="access_ai_user_question",
        )
    else:
        user_question = suggested_question

    if st.button(
        "Ask AI assistant about this access scenario",
        key="ask_access_scenario_ai",
    ):
        if not user_question:
            st.warning("Please enter a question first.")
            return

        with st.spinner("Generating access-scenario explanation..."):
            answer = ask_tab_agent(
                context_type="access_scenario",
                context_title="Latest access scenario: added amenities",
                context_data=scenario_context,
                user_question=user_question,
            )

        st.markdown("#### Assistant answer")
        st.write(answer)

def show_wijk_diagnosis_ai_assistant(selected_wijk, row, diagnosis, amenity_summary, recommended_focus):
    """Show a cautious AI assistant for the selected wijk diagnosis tab."""
    st.markdown("---")
    st.subheader("AI assistant — Wijk diagnosis")

    diagnosis_text = make_wijk_diagnosis_text(row, diagnosis)

    # Build compact socio-spatial context if available.
    context_table = build_context_comparison_table(row, df)
    context_records = (
        context_table.to_dict("records")
        if context_table is not None and not context_table.empty
        else []
    )

    # Build model signal context if available.
    model_signal_items = build_model_signal_items(row)

    wijk_context = {
        "context_type": "Selected wijk diagnosis",
        "interpretation_scope": (
            "This tab describes one selected wijk using access score, usage score, access-usage gap, "
            "policy category, amenity profile, socio-spatial context, and optional model signal. "
            "It is descriptive and does not prove causality."
        ),
        "selected_wijk": selected_wijk,
        "core_indicators": {
            "access_score": row.get("access_score"),
            "usage_score_percent": row.get("usage_score"),
            "access_usage_gap": row.get("access_usage_gap"),
            "policy_category": row.get("policy_category"),
            "recommended_focus": recommended_focus,
        },
        "policy_diagnosis": {
            "classification_reason": diagnosis_text.get("classification_reason"),
            "policy_logic": diagnosis_text.get("policy_logic"),
            "best_first_action_rule_based": diagnosis_text.get("best_action"),
            "note": (
                "These are rule-based dashboard interpretations. They are not causal proof "
                "and should be read as policy-support indications."
            ),
        },
        "amenity_profile": {
            "weakest_amenity": amenity_summary.get("weakest_amenity"),
            "weakest_amenity_score": amenity_summary.get("weakest_score"),
            "strongest_amenity": amenity_summary.get("strongest_amenity"),
            "strongest_amenity_score": amenity_summary.get("strongest_score"),
            "amenity_imbalance": amenity_summary.get("imbalance"),
            "amenity_scores": (
                amenity_summary["audit"].to_dict("records")
                if "audit" in amenity_summary and amenity_summary["audit"] is not None
                else []
            ),
        },
        "socio_spatial_context": {
            "comparison_with_eindhoven_average": context_records,
            "overall_interpretation": make_overall_context_interpretation(row, df)
            if context_records
            else "No socio-spatial context data available.",
        },
        "model_signal": {
            "model_signal_items": model_signal_items,
            "interpretation": get_model_signal_interpretation(row),
        },
        "limitations": [
            "This is a wijk-level descriptive diagnosis.",
            "The dashboard does not prove why usage is high or low.",
            "A weak amenity score does not automatically mean that adding that amenity is the best intervention.",
            "Policy category should be interpreted together with the maps, bike-shed, and scenario outputs.",
        ],
    }

    st.caption(
        "This assistant explains the selected wijk diagnosis using the dashboard indicators. "
        "It does not decide what policy must be implemented."
    )

    suggested_question = st.selectbox(
        "Suggested questions",
        [
            "Write my own question",
            "Summarize this wijk diagnosis.",
            "Why is this wijk classified this way?",
            "Is this mainly an access issue or a usage issue?",
            "Which amenity is weakest and what does that mean?",
            "What can and cannot be concluded from this wijk diagnosis?",
        ],
        key="wijk_ai_suggested_question",
    )

    if suggested_question == "Write my own question":
        user_question = st.text_area(
            "Ask a question about this wijk diagnosis",
            placeholder="For example: Why is this wijk a policy opportunity?",
            height=90,
            key="wijk_ai_user_question",
        )
    else:
        user_question = suggested_question

    if st.button("Ask AI assistant about this wijk", key="ask_wijk_ai"):
        if not user_question:
            st.warning("Please enter a question first.")
            return

        with st.spinner("Generating wijk explanation..."):
            answer = ask_tab_agent(
                context_type="wijk_diagnosis",
                context_title=f"Wijk diagnosis for {selected_wijk}",
                context_data=wijk_context,
                user_question=user_question,
            )

        st.markdown("#### Assistant answer")
        st.write(answer)



def show_overview_ai_assistant():
    """Show a cautious AI assistant for the City overview tab."""
    st.markdown("---")
    st.subheader("AI assistant — City overview")

    overview_context = {
        "context_type": "City-wide overview",
        "interpretation_scope": (
            "This tab summarizes Eindhoven-wide access, usage, access-usage mismatch, "
            "policy categories, and spatial indicator patterns. It is descriptive and does not prove causality."
        ),
        "city_summary": {
            "number_of_wijken": int(city_summary["n_wijken"]),
            "mean_access_score": round(float(city_summary["mean_access"]), 1),
            "mean_usage_score_percent": round(float(city_summary["mean_usage"]), 1),
            "policy_opportunities": int(city_summary["n_policy_opportunity"]),
            "underserved_areas": int(city_summary["n_underserved"]),
        },
        "policy_category_counts": (
            df_display["policy_category"]
            .value_counts(dropna=False)
            .to_dict()
        ),
        "selected_spatial_layer": {
            "metric": map_metric,
            "metric_label": get_metric_label(map_metric),
            "meaning": (
                "This selected spatial layer ranks wijken by the chosen dashboard indicator. "
                "For amenity access layers, higher values mean better measured access to that amenity within the dashboard calculation. "
                "It does not measure cycling infrastructure quality or actual behaviour."
            ),
        },
        "highest_wijken_on_selected_metric": (
            df_display[["wijknaam", "policy_category", map_metric]]
            .dropna(subset=[map_metric])
            .sort_values(map_metric, ascending=False)
            .head(5)
            .rename(columns={
                "wijknaam": "Wijk",
                "policy_category": "Policy category",
                map_metric: "Selected metric value",
            })
            .to_dict("records")
        ),
        "lowest_wijken_on_selected_metric": (
            df_display[["wijknaam", "policy_category", map_metric]]
            .dropna(subset=[map_metric])
            .sort_values(map_metric, ascending=True)
            .head(5)
            .rename(columns={
                "wijknaam": "Wijk",
                "policy_category": "Policy category",
                map_metric: "Selected metric value",
            })
            .to_dict("records")
        ),
        "limitations": [
            "This overview is descriptive.",
            "Policy categories are based on access, usage, and access-usage gap indicators.",
            "The overview does not prove why usage is high or low.",
            "The selected spatial layer only describes one indicator at a time.",
        ],
    }

    st.caption(
        "This assistant explains the city-wide overview and selected spatial layer. "
        "It does not make causal claims or decide which policy should be implemented."
    )



    suggested_question = st.selectbox(
        "Suggested questions",
        [
            "Write my own question",
            "Summarize the main city-wide patterns.",
            "Which policy categories are most visible in Eindhoven?",
            "What does the selected spatial layer show?",
            "Which wijken score highest and lowest on the selected indicator?",
            "What can and cannot be concluded from this overview?",
        ],
        key="overview_ai_suggested_question",
    )

    if suggested_question == "Write my own question":
        user_question = st.text_area(
            "Ask a question about the city overview",
            placeholder="For example: What does the overview suggest about access-usage mismatches?",
            height=90,
            key="overview_ai_user_question",
        )
    else:
        user_question = suggested_question

    if st.button("Ask AI assistant about this overview", key="ask_overview_ai"):
        if not user_question:
            st.warning("Please enter a question first.")
            return

        with st.spinner("Generating overview explanation..."):
            answer = ask_tab_agent(
                context_type="city_overview",
                context_title="City-wide access and usage overview",
                context_data=overview_context,
                user_question=user_question,
            )

        st.markdown("#### Assistant answer")
        st.write(answer)




def show_usage_model_ai_assistant():
    """Show a cautious AI assistant for the Usage model sensitivity subtab only."""
    st.markdown("---")
    st.subheader("AI assistant — Usage model sensitivity")

    if "latest_usage_model_context" not in st.session_state:
        st.info(
            "Define a trip/person profile first. The assistant can then explain the model prediction, "
            "distance sensitivity, and comparison results."
        )
        return

    usage_context = st.session_state["latest_usage_model_context"]

    st.caption(
        "This assistant explains the selected single-trip model output. "
        "It does not estimate causal policy effects and does not predict the result of adding amenities."
    )

    st.warning(
        "The assistant only explains the model sensitivity output. "
        "It does not claim that a policy intervention will change behaviour."
    )

    

    suggested_question = st.selectbox(
        "Suggested questions",
        [
            "Write my own question",
            "Summarize this model prediction.",
            "What does the distance sensitivity show?",
            "What changes in the comparison chart?",
            "What can and cannot be concluded from this usage model output?",
            "Which input assumptions are most important to inspect further?",
        ],
        key="usage_ai_suggested_question",
    )

    if suggested_question == "Write my own question":
        user_question = st.text_area(
            "Ask a question about this usage model output",
            placeholder="For example: What does this prediction say, and what should I not conclude from it?",
            height=90,
            key="usage_ai_user_question",
        )
    else:
        user_question = suggested_question

    if st.button(
        "Ask AI assistant about this usage model output",
        key="ask_usage_model_ai",
    ):
        if not user_question:
            st.warning("Please enter a question first.")
            return

        with st.spinner("Generating usage-model explanation..."):
            answer = ask_tab_agent(
                context_type="usage_model_sensitivity",
                context_title="Latest usage-side model sensitivity output",
                context_data=usage_context,
                user_question=user_question,
            )

        st.markdown("#### Assistant answer")
        st.write(answer)






# ============================================================
# Header
# ============================================================

st.title("Eindhoven Active Mobility Policy Tool")

st.caption(
    "Eindhoven prototype for diagnosing access–usage mismatches, testing cautious scenarios, "
    "and translating model outputs into policy advice."
)

st.info(
    "Core finding: in Eindhoven, accessibility alone does not reliably predict active-transport usage. "
    "The app therefore separates direct access improvements from behavioural/model-based sensitivity results."
)

# ============================================================
# Tabs
# ============================================================

tab_overview, tab_diagnosis, tab_scenario = st.tabs([
    "1. City overview",
    "2. Wijk diagnosis",
    "3. Scenario builder",
])

# ============================================================
# Tab 1 — City overview
# ============================================================

with tab_overview:
    st.header("City overview")

    st.markdown(
        "This overview helps policymakers first identify priority wijken, then inspect whether the issue is related to access, usage, or a mismatch between the two. "
        "The selected spatial layers below provide more detail on where specific access or usage problems occur."
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Wijken", city_summary["n_wijken"])
    c2.metric("Mean access", f"{city_summary['mean_access']:.1f}")
    c3.metric("Mean usage", f"{city_summary['mean_usage']:.1f}%")
    c4.metric("Policy opportunities", city_summary["n_policy_opportunity"])
    c5.metric("Underserved areas", city_summary["n_underserved"])

    st.markdown("---")

    col_map, col_rank = st.columns([1.45, 1.15])

    with col_map:
        st.plotly_chart(
            make_wijk_map(
                df_display,
                "policy_category",
                "Policy diagnosis by wijk",
                center_lat=51.4490,
                legend_y=0.99,
            ),
            use_container_width=True,
        )

    with col_rank:
        st.subheader("Policy priority overview")

        priority_table = make_policy_priority_table(df_display)
        styled_priority_table = style_policy_priority_table(priority_table)

        st.dataframe(
            styled_priority_table,
            hide_index=True,
            use_container_width=True,
            height=510,
        )

        st.caption(
            "All 20 wijken are shown. By default, the table is ordered from highest policy concern to strongest performance, with no-data rows placed at the bottom. "
            "Column headers can still be used to sort the table differently."
        )

    st.markdown("---")

    st.subheader("Access–Usage Explorer")

    st.plotly_chart(
        make_access_usage_scatter(df_display),
        use_container_width=True,
    )

    st.caption(
        "Dashed lines show the median access and usage scores. Wijken in the high-access/low-usage quadrant are policy opportunities: access is available, "
        "but active-transport usage remains relatively weak. Low-access/low-usage wijken indicate a stronger case for access-side interventions."
    )

    st.markdown("---")

    st.subheader("Spatial policy map")

    st.markdown(
        "Select one spatial indicator to inspect where specific access or usage problems are located. "
        "The map shows the geographic pattern, while the bar chart below compares the same indicator across all wijken within each policy category."
    )

    spatial_layer_options = [
        "access_score",
        "usage_score",
        "access_usage_gap",
        "hospital_score",
        "gp_score",
        "primary_school_score",
        "secondary_school_score",
        "mbo_hbo_wo_score",
        "supermarket_score",
    ]

    map_metric = st.selectbox(
        "Select spatial layer",
        spatial_layer_options,
        format_func=get_metric_label,
        key="overview_policy_map_layer",
    )

    st.plotly_chart(
        make_wijk_map(
            df_display,
            map_metric,
            f"Spatial pattern — {get_metric_label(map_metric)}",
            center_lat=51.4450,
            zoom=10.85,
        ),
        use_container_width=True,
    )

    st.subheader(f"Wijk comparison — {get_metric_label(map_metric)}")

    st.plotly_chart(
        make_spatial_metric_bar(df_display, map_metric),
        use_container_width=True,
    )

    st.caption(
        "The bar chart uses the same indicator as the map. Within each policy category, wijken are ordered from low to high, "
        "so the weakest-performing wijken appear first."
    )

    show_overview_ai_assistant()
# ============================================================
# Tab 2 — Wijk diagnosis
# ============================================================

with tab_diagnosis:
    st.header("Wijk diagnosis")

    st.markdown(
        "After selecting a wijk from the City overview, this page explains its access–usage position, "
        "amenity profile, socio-spatial context, and behavioural model signal."
    )

    selected_wijk, row = select_wijk("diagnosis_wijk")
    st.session_state["selected_wijk_name"] = selected_wijk
    diagnosis = make_diagnosis(row)
    amenity_summary = get_amenity_summary(row)
    recommended_focus = get_recommended_focus(row)

    # ========================================================
    # 1. Policy summary
    # ========================================================

    st.subheader("1. Policy summary")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Access score", format_score(row.get("access_score")))
    k2.metric("Usage score", format_percentage(row.get("usage_score")))
    k3.metric("Access–usage gap", format_score(row.get("access_usage_gap")))
    k4.metric(
        "Category",
        get_short_category_label(row.get("policy_category", "Unknown")),
    )

    s1, s2 = st.columns([1.35, 1])

    with s1:
        show_text_card(
            "Weakest amenity",
            amenity_summary["weakest_amenity"],
            "Score: "
            + (
                "No data"
                if amenity_summary["weakest_score"] is None
                else f"{amenity_summary['weakest_score']:.1f}"
            ),
        )

    with s2:
        show_text_card("Recommended focus", recommended_focus)

    st.markdown("---")

    # ========================================================
    # 2. Why this wijk is classified this way
    # ========================================================

    st.subheader("2. Why this wijk is classified this way")

    scatter_col, text_col = st.columns([1.35, 1])

    with scatter_col:
        st.plotly_chart(
            make_selected_wijk_scatter(df_display, selected_wijk),
            use_container_width=True,
            config=PLOT_CONFIG,
        )
        st.caption(
            "Dashed lines show Eindhoven median access and usage. The highlighted point shows the selected wijk's position in the access–usage space."
        )

    with text_col:
        diagnosis_text = make_wijk_diagnosis_text(row, diagnosis)

        st.markdown(f"**Classification logic**  \n{diagnosis_text['classification_reason']}")
        st.markdown(f"**Policy logic**  \n{diagnosis_text['policy_logic']}")
        st.markdown(f"**Best first action**  \n{diagnosis_text['best_action']}")

        st.info(
            "Interpret this as a policy-support diagnosis, not as a causal proof. "
            "The category indicates which type of intervention is most plausible based on the current indicators."
        )

        if get_policy_category_label(row.get("policy_category")) == "Policy opportunity":
            st.warning(
                "Because this wijk already has relatively high overall access, the weakest amenity should be read as a secondary access detail, "
                "not as the main explanation for low active-transport usage."
            )

    st.markdown("---")

    # ========================================================
    # 3. 10-minute bike-shed
    # ========================================================

    st.subheader("3. 10-minute bike-shed")

    st.markdown(
        "Select a buurt inside the selected wijk to inspect which buurten and amenities are reachable within the 10-minute cycling threshold."
    )

    selected_wijkcode = str(row.get("wijkcode"))
    buurten_for_wijk = (
        buurt_access_df[buurt_access_df["wijkcode"].astype(str) == selected_wijkcode]
        .copy()
        .sort_values("buurtnaam")
    )

    if buurten_for_wijk.empty:
        st.warning("No buurt-level access data is available for this wijk.")
    else:
        buurten_for_wijk["label"] = (
            buurten_for_wijk["buurtnaam"].astype(str)
            + " ("
            + buurten_for_wijk["buurtcode"].astype(str)
            + ")"
        )

        selected_buurt_label = st.selectbox(
            "Select origin buurt for bike-shed",
            list(buurten_for_wijk["label"]),
            key="diagnosis_bikeshed_buurt",
        )

        selected_buurtcode = str(
            buurten_for_wijk.loc[
                buurten_for_wijk["label"] == selected_buurt_label,
                "buurtcode",
            ].iloc[0]
        )

        bikeshed_summary = make_bikeshed_summary(selected_buurtcode)
        amenity_reach_table = build_bikeshed_amenity_table(selected_buurtcode)
        reachable_table = build_reachable_buurten_table(selected_buurtcode)

        if bikeshed_summary:
            b1, b2, b3 = st.columns(3)
            b1.metric("Reachable buurten", bikeshed_summary["reachable_buurten"])
            b2.metric("Reachable amenities", format_score(bikeshed_summary["reachable_amenities"]))
            b3.metric("Buurt access score", format_score(bikeshed_summary["bike_shed_access_score"]))

        bikeshed_map = make_bikeshed_map(selected_buurtcode, selected_wijkcode)
        if bikeshed_map is not None:
            st.markdown(
                """
                <div style="
                    display: flex;
                    justify-content: center;
                    gap: 28px;
                    align-items: center;
                    background-color: white;
                    border: 2px solid black;
                    padding: 8px 14px;
                    margin: 8px auto 10px auto;
                    width: fit-content;
                    color: black;
                    font-size: 14px;
                ">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="width: 14px; height: 14px; background-color: #08306b; border: 1.5px solid black; display: inline-block;"></span>
                        <span>Selected</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="width: 14px; height: 14px; background-color: #9ecae1; border: 1.5px solid black; display: inline-block;"></span>
                        <span>Reachable</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="width: 14px; height: 14px; background-color: #d9d9d9; border: 1.5px solid black; display: inline-block;"></span>
                        <span>Other</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                bikeshed_map,
                use_container_width=True,
                config=PLOT_CONFIG,
            )
        else:
            st.warning(
                "Bike-shed polygon map is not available because `data/buurt_geometry.geojson` is missing or its buurt-code property could not be detected. "
                "The reachable-buurt and amenity tables below still use the OD bike-shed calculation."
            )

        col_reach, col_amenity = st.columns([1.1, 1])
        with col_reach:
            st.markdown("**Reachable buurten within 10 minutes**")
            st.dataframe(
                reachable_table,
                hide_index=True,
                use_container_width=True,
                height=300,
            )

        with col_amenity:
            st.markdown("**Amenities reachable from selected buurt**")
            st.dataframe(
                amenity_reach_table,
                hide_index=True,
                use_container_width=True,
            )

        st.caption(
            "The bike-shed uses the same reachable-buurt pairs as the access index: destination buurten reachable from the selected origin buurt within the 10-minute cycling threshold. "
            "Reachable within 10 min is the physical amenity count; access score is a percentile-based benchmark compared with all Eindhoven buurten. "
            "This means tied zero counts, such as no hospital within 10 minutes, can still receive a score above 0."
        )

    st.markdown("---")

    # ========================================================
    # 4. Amenity profile
    # ========================================================

    st.subheader("4. Amenity profile")

    a1, a2, a3 = st.columns([1.2, 1.2, 1])

    with a1:
        show_text_card(
            "Weakest amenity",
            amenity_summary["weakest_amenity"],
            "Score: "
            + (
                "No data"
                if amenity_summary["weakest_score"] is None
                else f"{amenity_summary['weakest_score']:.1f}"
            ),
        )

    with a2:
        show_text_card(
            "Strongest amenity",
            amenity_summary["strongest_amenity"],
            "Score: "
            + (
                "No data"
                if amenity_summary["strongest_score"] is None
                else f"{amenity_summary['strongest_score']:.1f}"
            ),
        )

    a3.metric(
        "Amenity imbalance",
        "No data" if amenity_summary["imbalance"] is None else f"{amenity_summary['imbalance']:.1f}",
    )

    amenity_left, amenity_right = st.columns([1.5, 1])

    with amenity_left:
        fig_profile = make_amenity_profile(row, selected_wijk)
        st.plotly_chart(
            fig_profile,
            use_container_width=True,
            config=PLOT_CONFIG,
        )

    with amenity_right:
        st.markdown("**Amenity scores**")
        st.dataframe(
            amenity_summary["audit"],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "A high imbalance means that one amenity category is much weaker than the rest, even when the overall access score looks acceptable."
        )

    st.markdown("---")

    # ========================================================
    # 5. Demographic and spatial context
    # ========================================================

    st.subheader("5. Demographic and spatial context")

    st.caption(
        "These indicators use the same neighbourhood characteristics and units as the report: cars per household, "
        "owner-occupied homes (%), single-family homes (%), population density (residents / km²), and urbanisation degree (addresses / km²). "
        "They help explain why access may not automatically translate into active mobility."
    )

    context_cards = build_context_cards(row, df)

    if context_cards:
        card_cols = st.columns(len(context_cards))

        for card_col, card in zip(card_cols, context_cards):
            with card_col:
                st.metric(card["label"], card["value"])
                st.caption(f"Eindhoven avg: {card['city_average']}")

    context_table = build_context_comparison_table(row, df)

    if not context_table.empty:
        st.markdown("**Compared with Eindhoven average**")
        st.dataframe(
            context_table,
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("**Overall socio-spatial interpretation**")
        st.info(make_overall_context_interpretation(row, df))

        with st.expander("Show indicator-level interpretation"):
            interpretation_table = build_context_interpretation_table(row, df)
            st.dataframe(
                interpretation_table,
                hide_index=True,
                use_container_width=True,
            )

        st.caption(
            "The comparison is descriptive. It does not prove causality, but it shows whether the selected wijk has a more car-oriented, suburban, or dense urban profile than Eindhoven on average."
        )
    else:
        st.warning(
            "No extra demographic indicators are available yet. Add the report indicators to `dashboard_data.csv` to complete this section."
        )

    if "modal_income_group" in row.index:
        st.markdown(f"**Modal income group:** {row.get('modal_income_group', 'Unknown')}")

    st.markdown("---")

    # ========================================================
    # 6. Behavioural model signal
    # ========================================================

    st.subheader("6. Behavioural model signal")

    model_signal_items = build_model_signal_items(row)

    if model_signal_items:
        m1, m2 = st.columns([1, 1.2])

        with m1:
            show_metric_table("Topic 2 model signal", model_signal_items)

        with m2:
            st.markdown("**Interpretation**")
            st.info(get_model_signal_interpretation(row))
            st.caption(
                "Positive prediction gap = observed active mobility is lower than the model expects. "
                "Negative prediction gap = observed active mobility is higher than the model expects. "
                "The prediction gap is shown in percentage points."
            )
    else:
        st.info(
            "Model-potential data has not been exported to the dashboard yet. "
            "Later, add `wijk_model_potential.csv` with observed active share, predicted active share, prediction gap, average trip distance, and model sample size."
        )



    # ========================================================
    # 6. Raw data
    # ========================================================



    show_wijk_diagnosis_ai_assistant(
        selected_wijk=selected_wijk,
        row=row,
        diagnosis=diagnosis,
        amenity_summary=amenity_summary,
        recommended_focus=recommended_focus,
    )
# ============================================================
# Tab 3 — Scenario builder
# ============================================================

with tab_scenario:
    st.header("What-if Scenario Builder")

    st.markdown(
        "The scenario builder separates **access-side interventions** from **usage-side model sensitivity**. "
        "The access tab simulates adding amenities in a selected buurt and recalculates access scores. "
        "The usage tab shows how the Topic 2 model responds to trip and person-profile assumptions."
    )

    access_tab, usage_tab = st.tabs([
        "Access: add amenities",
        "Usage: model sensitivity",
    ])

    with access_tab:
        st.subheader("Access scenario: add amenities across buurten")

        st.caption(
            "Add one or more interventions. Each intervention can target a different wijk, buurt, amenity type, and number of amenities. "
            "All interventions are calculated together as one combined scenario."
        )

        if "access_interventions" not in st.session_state:
            st.session_state.access_interventions = [
                {
                    "wijkcode": None,
                    "buurtcode": None,
                    "amenity": "hospital",
                    "n_added": 1,
                }
            ]

        col_add, col_remove = st.columns([1, 1])

        with col_add:
            if st.button(
                "Add extra intervention",
                key="add_access_intervention",
            ):
                st.session_state.access_interventions.append(
                    {
                        "wijkcode": None,
                        "buurtcode": None,
                        "amenity": "hospital",
                        "n_added": 1,
                    }
                )

        with col_remove:
            if st.button(
                "Remove last intervention",
                key="remove_access_intervention",
            ):
                if len(st.session_state.access_interventions) > 1:
                    st.session_state.access_interventions.pop()
                else:
                    st.warning("At least one intervention is required.")

        st.markdown("---")

        wijk_options = (
            buurt_access_df[["wijkcode", "wijknaam2025"]]
            .drop_duplicates()
            .sort_values("wijknaam2025")
            .copy()
        )

        wijk_options["label"] = (
            wijk_options["wijknaam2025"].astype(str)
            + " ("
            + wijk_options["wijkcode"].astype(str)
            + ")"
        )

        label_to_wijkcode = dict(
            zip(
                wijk_options["label"],
                wijk_options["wijkcode"],
            )
        )

        wijkcode_to_label = dict(
            zip(
                wijk_options["wijkcode"],
                wijk_options["label"],
            )
        )

        interventions = []

        for i, intervention in enumerate(st.session_state.access_interventions):
            st.markdown(f"### Intervention {i + 1}")

            c1, c2, c3, c4 = st.columns([1.3, 1.3, 1.1, 0.8])

            with c1:
                current_wijkcode = intervention.get("wijkcode")

                if current_wijkcode in wijkcode_to_label:
                    default_wijk_index = list(wijk_options["label"]).index(
                        wijkcode_to_label[current_wijkcode]
                    )
                else:
                    default_wijk_index = 0
                    default_wijk_name = st.session_state.get("selected_wijk_name")
                    default_wijkcode_from_diagnosis = get_wijkcode_for_wijknaam(default_wijk_name)
                    if default_wijkcode_from_diagnosis in wijkcode_to_label:
                        default_wijk_index = list(wijk_options["label"]).index(
                            wijkcode_to_label[default_wijkcode_from_diagnosis]
                        )

                selected_wijk_label_i = st.selectbox(
                    "Wijk",
                    wijk_options["label"],
                    index=default_wijk_index,
                    key=f"intervention_wijk_{i}",
                )

                selected_wijkcode_i = label_to_wijkcode[selected_wijk_label_i]

            with c2:
                buurten_in_wijk = (
                    buurt_access_df[
                        buurt_access_df["wijkcode"] == selected_wijkcode_i
                    ]
                    .copy()
                    .sort_values("buurtnaam")
                )

                buurten_in_wijk["label"] = (
                    buurten_in_wijk["buurtnaam"].astype(str)
                    + " ("
                    + buurten_in_wijk["buurtcode"].astype(str)
                    + ")"
                )

                buurt_labels = list(buurten_in_wijk["label"])

                label_to_buurtcode = dict(
                    zip(
                        buurten_in_wijk["label"],
                        buurten_in_wijk["buurtcode"],
                    )
                )

                buurtcode_to_label = dict(
                    zip(
                        buurten_in_wijk["buurtcode"],
                        buurten_in_wijk["label"],
                    )
                )

                current_buurtcode = intervention.get("buurtcode")

                if current_buurtcode in buurtcode_to_label:
                    default_buurt_index = buurt_labels.index(
                        buurtcode_to_label[current_buurtcode]
                    )
                else:
                    default_buurt_index = 0

                selected_buurt_label_i = st.selectbox(
                    "Buurt",
                    buurt_labels,
                    index=default_buurt_index,
                    key=f"intervention_buurt_{i}",
                )

                selected_buurtcode_i = label_to_buurtcode[selected_buurt_label_i]

            with c3:
                amenity_labels = [
                    AMENITY_LABELS[cat]
                    for cat in ALL_CATEGORIES
                ]

                label_to_amenity = {
                    AMENITY_LABELS[cat]: cat
                    for cat in ALL_CATEGORIES
                }

                amenity_to_label = {
                    cat: AMENITY_LABELS[cat]
                    for cat in ALL_CATEGORIES
                }

                current_amenity = intervention.get("amenity", "hospital")
                default_amenity_label = amenity_to_label.get(
                    current_amenity,
                    "Hospital",
                )
                default_amenity_index = amenity_labels.index(default_amenity_label)

                selected_amenity_label_i = st.selectbox(
                    "Amenity type",
                    amenity_labels,
                    index=default_amenity_index,
                    key=f"intervention_amenity_{i}",
                )

                selected_amenity_i = label_to_amenity[selected_amenity_label_i]

            with c4:
                n_added_i = st.number_input(
                    "Number",
                    min_value=1,
                    max_value=50,
                    value=int(intervention.get("n_added", 1)),
                    step=1,
                    key=f"intervention_n_added_{i}",
                )

            st.session_state.access_interventions[i] = {
                "wijkcode": selected_wijkcode_i,
                "buurtcode": selected_buurtcode_i,
                "amenity": selected_amenity_i,
                "n_added": n_added_i,
            }

            interventions.append({
                "wijkcode": selected_wijkcode_i,
                "buurtcode": selected_buurtcode_i,
                "amenity": selected_amenity_i,
                "n_added": n_added_i,
            })

            st.markdown("---")

        duplicate_interventions = find_duplicate_interventions(interventions)
        if not duplicate_interventions.empty:
            st.warning(
                "One or more interventions duplicate an earlier entry. Consider increasing the Number field instead of adding the same wijk/buurt/amenity combination twice."
            )
            st.dataframe(
                duplicate_interventions,
                hide_index=True,
                use_container_width=True,
            )

        if st.button(
            "Run combined access scenario",
            key="run_combined_access_scenario",
        ):
            scenario = simulate_multiple_amenity_additions(
                buurt_df=buurt_access_df,
                reachable_pairs=reachable_pairs_df,
                amenity_weights=amenity_weights,
                interventions=interventions,
            )

            impact = scenario["impact_summary"]
            result_table = scenario["result_table"].copy()
            intervention_table = scenario["intervention_table"].copy()

            result_table = clean_scenario_numeric_columns(
                result_table,
                cols=("Before", "After", "Change"),
                decimals=2,
            )

            after_wijk_scores_display = build_after_wijk_scores_table(
                scenario["after_wijk_df"]
            )

            buurt_details_display = build_buurt_details_table(
                scenario["after_buurt_df"]
            )

            st.markdown("---")

            # ========================================================
            # Applied interventions
            # ========================================================

            st.subheader("Applied interventions")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Number of interventions",
                impact["n_interventions"],
            )

            c2.metric(
                "Affected buurten",
                impact["affected_buurten"],
            )

            c3.metric(
                "Affected wijken",
                impact["affected_wijken"],
            )

            applied_interventions_display = intervention_table[[
                "wijknaam2025",
                "buurtnaam",
                "amenity_label",
                "n_added",
                "affected_buurten",
            ]].rename(columns={
                "wijknaam2025": "Wijk",
                "buurtnaam": "Buurt",
                "amenity_label": "Amenity",
                "n_added": "Number added",
                "affected_buurten": "Affected buurten",
            })

            st.dataframe(
                applied_interventions_display,
                hide_index=True,
                use_container_width=True,
            )

            st.markdown("---")
            st.subheader("Scenario Summary")

            # ========================================================
            # 1. Main scenario impact
            # ========================================================

            st.markdown("### 1. Main Scenario Impact")

            ehv_total_access_rows = result_table[
                (result_table["Level"] == "Eindhoven")
                & (result_table["Metric"] == "Total access score")
            ].copy()

            if not ehv_total_access_rows.empty:
                ehv_total_access = ehv_total_access_rows.iloc[0]

                st.metric(
                    "Eindhoven access score",
                    f"{ehv_total_access['After']:.2f}",
                    f"{ehv_total_access['Change']:+.2f}",
                )
            else:
                st.warning(
                    "No Eindhoven total access score found in the scenario result table."
                )

            affected_wijk_cards = build_affected_wijk_cards_table(
                after_wijk_scores_display
            )

            if not affected_wijk_cards.empty:
                st.markdown("#### Affected wijken")

                n_cols = min(3, len(affected_wijk_cards))
                wijk_cols = st.columns(n_cols)

                for idx, (_, card_row) in enumerate(
                    affected_wijk_cards.iterrows()
                ):
                    with wijk_cols[idx % n_cols]:
                        st.metric(
                            card_row["Wijk"],
                            f"{card_row['Wijk access score']:.2f}",
                            f"{card_row['Access change']:+.2f}",
                        )
            else:
                st.info("No wijk-level access score changes were detected.")

            scenario_interpretation = build_scenario_policy_interpretation(
                impact,
                intervention_table,
                after_wijk_scores_display,
            )

            st.session_state["latest_scenario_result"] = {
                "impact_summary": impact,
                "interventions": applied_interventions_display.to_dict("records"),
                "policy_interpretation": scenario_interpretation,
            }

            # Store rich access-scenario context for the Access-subtab AI assistant.
            # This uses the latest scenario that was actually run in this subtab.
            affected_wijk_cards_for_ai = affected_wijk_cards.copy()

            if not affected_wijk_cards_for_ai.empty:
                affected_wijk_cards_for_ai = affected_wijk_cards_for_ai.sort_values(
                    "Access change",
                    ascending=False,
                )

            buurt_details_for_ai = buurt_details_display.copy()

            if "Access change" in buurt_details_for_ai.columns:
                buurt_details_for_ai["Access change"] = pd.to_numeric(
                    buurt_details_for_ai["Access change"],
                    errors="coerce",
                ).fillna(0)

                buurt_details_for_ai = buurt_details_for_ai[
                    buurt_details_for_ai["Access change"].abs() > 0.0001
                ].copy()

                buurt_details_for_ai = buurt_details_for_ai.sort_values(
                    "Access change",
                    ascending=False,
                )

            st.session_state["latest_access_scenario_context"] = {
                "scenario_type": "Access-side amenity addition scenario",
                "interpretation_scope": (
                    "This scenario recalculates 10-minute biking access after adding amenities. "
                    "It does not causally predict changes in active mobility usage."
                ),
                "impact_summary": impact,
                "applied_interventions": applied_interventions_display.to_dict("records"),
                "rule_based_policy_interpretation": scenario_interpretation,
                "eindhoven_result_table": result_table.to_dict("records"),
                "affected_wijken_ranked": affected_wijk_cards_for_ai.to_dict("records"),
                "after_wijk_scores": after_wijk_scores_display.to_dict("records"),
                "affected_buurt_details_top_50": buurt_details_for_ai.head(50).to_dict("records"),
            }

            st.markdown("### 2. Policy interpretation")

            pi1, pi2, pi3 = st.columns(3)
            with pi1:
                st.markdown("**Access effect**")
                st.info(scenario_interpretation["Access effect"])
            with pi2:
                st.markdown("**Usage implication**")
                st.info(scenario_interpretation["Usage implication"])
            with pi3:
                st.markdown("**Recommended follow-up**")
                st.info(scenario_interpretation["Recommended follow-up"])

            with st.expander("Advanced details: after-scenario wijk scores", expanded=False):
                st.dataframe(
                    after_wijk_scores_display,
                    hide_index=True,
                    use_container_width=True,
                )

                st.caption(
                    "This table is wijk-level only. It shows each wijk, population, total amenities, "
                    "wijk access score and change, plus for each amenity type the count, access score, and change."
                )

            with st.expander("Advanced details: buurt-level values"):

                st.dataframe(
                    buurt_details_display,
                    hide_index=True,
                    use_container_width=True,
                )

                st.caption(
                    "This table is buurt-level. It shows total amenities per buurt, total reachable amenities per buurt, "
                    "and per amenity type the total, reachable count, and access score."
                )

            with st.expander("Advanced details: raw scenario result table"):

                st.dataframe(
                    result_table,
                    hide_index=True,
                    use_container_width=True,
                )

            st.caption(
                "Physical amenity counts are summed at buurt, wijk, and Eindhoven level. "
                "Scenario access scores are compared to the original Eindhoven baseline distribution, "
                "so unchanged areas remain stable while areas with improved reachable amenities can increase. "
                "All interventions are calculated together as one combined scenario."
            )

        # AI assistant only for the Access subtab.
        # It is outside the run-button block so it remains visible after Streamlit reruns.
        show_access_scenario_ai_assistant()

    # --------------------------------------------------------
    # Usage tab — old Prediction Tool moved here
    # --------------------------------------------------------

    with usage_tab:
        st.header("Usage-side model sensitivity")

        st.markdown(
            "Use this tool to inspect how the Topic 2 Gradient Boosting model responds to trip distance, trip purpose, age group, income group, and PC4 context. "
            "It does not estimate the causal effect of adding amenities."
        )

        st.subheader("1. Define a trip/person profile")

        col1, col2, col3 = st.columns(3)

        with col1:
            distance_km = st.number_input(
                "Trip distance in km",
                min_value=0.0,
                value=2.0,
                step=0.1,
                key="prediction_distance_km",
                help="The model uses AfstV in hectometres. 3 km equals AfstV = 30.",
            )

            purpose_label = st.selectbox(
                "Trip purpose",
                list(PURPOSE_OPTIONS.keys()),
                index=list(PURPOSE_OPTIONS.keys()).index("8 - Winkelen")
                if "8 - Winkelen" in PURPOSE_OPTIONS
                else 0,
                key="prediction_purpose",
            )

            doel = PURPOSE_OPTIONS[purpose_label]

        with col2:
            age_group = st.selectbox(
                "Age group",
                AGE_GROUPS,
                index=AGE_GROUPS.index("Adult (30-44)")
                if "Adult (30-44)" in AGE_GROUPS
                else 0,
                key="prediction_age_group",
            )

            income_group = st.selectbox(
                "Income group",
                INCOME_GROUPS,
                index=INCOME_GROUPS.index("Middle-low")
                if "Middle-low" in INCOME_GROUPS
                else 0,
                key="prediction_income_group",
            )

        with col3:
            neighbourhood_proxy = st.selectbox(
                "Residential PC4 area",
                PC4_VALUES,
                index=PC4_VALUES.index("5611")
                if "5611" in PC4_VALUES
                else 0,
                key="prediction_pc4",
                help="PC4 postcode area used as neighbourhood proxy in the Topic 2 model.",
            )

        base_profile = {
            "distance_km": distance_km,
            "doel": doel,
            "age_group": age_group,
            "income_group": income_group,
            "neighbourhood_proxy": neighbourhood_proxy,
        }

        input_rows = make_weighted_input_rows(
            distance_km=distance_km,
            doel=doel,
            age_group=age_group,
            income_group=income_group,
            neighbourhood_proxy=neighbourhood_proxy,
        )

        prediction_result = predict_profile(input_rows)

        st.subheader("2. Model prediction")

        pred_col1, pred_col2, pred_col3 = st.columns(3)

        pred_col1.metric(
            "Predicted probability",
            f"{prediction_result['probability']:.1%}",
        )

        pred_col2.metric(
            "Predicted class",
            "Active" if prediction_result["prediction"] == 1 else "Not active",
        )

        pred_col3.metric(
            "Internal profiles",
            prediction_result["n_internal_profiles"],
        )

        st.caption(
            "The prediction is calculated as a weighted average over underlying ODiN age and income codes within the selected groups."
        )

        with st.expander("Show internal weighted model inputs"):
            st.dataframe(
                pd.DataFrame(input_rows),
                use_container_width=True,
            )

        st.markdown(
            f"**Probability range across internal profiles:** "
            f"{prediction_result['min_probability']:.1%} – {prediction_result['max_probability']:.1%}"
        )

        st.subheader("3. Distance sensitivity")

        distance_values_km = [
            0.5,
            1.0,
            1.5,
            2.0,
            2.5,
            3.0,
            4.0,
            5.0,
        ]

        distance_df = distance_sensitivity(
            base_profile,
            distance_km_values=distance_values_km,
        )

        fig_distance = px.line(
            distance_df,
            x="distance_km",
            y="probability",
            markers=True,
            labels={
                "distance_km": "Trip distance in km",
                "probability": "Predicted probability",
            },
            title="Distance sensitivity of active mobility prediction",
        )

        fig_distance.update_yaxes(tickformat=".0%")

        st.plotly_chart(
            fig_distance,
            use_container_width=True,
            config=PLOT_CONFIG,
        )

        with st.expander("Show distance sensitivity data"):
            st.dataframe(
                distance_df,
                use_container_width=True,
            )

        st.subheader("4. Compare model predictions")

        comparison_type = st.selectbox(
            "Compare by",
            ["Trip purpose", "Age group", "Income group"],
            key="prediction_comparison_type",
        )

        if comparison_type == "Trip purpose":
            comparison_df = compare_trip_purposes(base_profile)

            fig_comparison = px.bar(
                comparison_df,
                x="purpose_label",
                y="probability",
                labels={
                    "purpose_label": "Trip purpose",
                    "probability": "Predicted probability",
                },
                title="Predicted active mobility by trip purpose",
            )

            fig_comparison.update_layout(xaxis_tickangle=-45)

        elif comparison_type == "Age group":
            comparison_df = compare_age_groups(base_profile)

            fig_comparison = px.bar(
                comparison_df,
                x="age_group",
                y="probability",
                labels={
                    "age_group": "Age group",
                    "probability": "Predicted probability",
                },
                title="Predicted active mobility by age group",
            )

            fig_comparison.update_layout(xaxis_tickangle=-45)

        else:
            comparison_df = compare_income_groups(base_profile)

            fig_comparison = px.bar(
                comparison_df,
                x="income_group",
                y="probability",
                labels={
                    "income_group": "Income group",
                    "probability": "Predicted probability",
                },
                title="Predicted active mobility by income group",
            )

        fig_comparison.update_yaxes(tickformat=".0%")

        st.plotly_chart(
            fig_comparison,
            use_container_width=True,
            config=PLOT_CONFIG,
        )

        with st.expander("Show comparison data"):
            st.dataframe(
                comparison_df,
                use_container_width=True,
            )
        # Store usage-model context for the Usage-subtab AI assistant.
        st.session_state["latest_usage_model_context"] = {
            "context_type": "Usage-side model sensitivity",
            "interpretation_scope": (
                "This tab explains the Topic 2 single-trip prediction model. "
                "It estimates active mobility probability for a selected trip/person profile. "
                "It does not estimate causal effects of adding amenities or changing policy."
            ),

            "selected_profile": {
                "distance_km": float(distance_km),
                "trip_purpose_label": purpose_label,
                "doel_code": float(doel),
                "age_group": age_group,
                "income_group": income_group,
                "residential_pc4": neighbourhood_proxy,
            },

            "model_prediction": {
                "predicted_probability": round(float(prediction_result["probability"]), 4),
                "predicted_probability_percent": round(float(prediction_result["probability"]) * 100, 1),
                "predicted_class": "Active" if prediction_result["prediction"] == 1 else "Not active",
                "n_internal_profiles": int(prediction_result["n_internal_profiles"]),
                "min_probability": round(float(prediction_result["min_probability"]), 4),
                "max_probability": round(float(prediction_result["max_probability"]), 4),
                "min_probability_percent": round(float(prediction_result["min_probability"]) * 100, 1),
                "max_probability_percent": round(float(prediction_result["max_probability"]) * 100, 1),
            },

            "distance_sensitivity": distance_df.round(4).to_dict("records"),

            "comparison": {
                "comparison_type": comparison_type,
                "comparison_data": comparison_df.round(4).to_dict("records"),
            },

            "city_overview": {
                "number_of_wijken": int(len(df_display)),
                "mean_access_score": round(float(df_display["access_score"].mean()), 1),
                "mean_usage_score": round(float(df_display["usage_score"].mean()), 1),
                "policy_opportunities": int((df_display["policy_category"] == "Policy opportunity").sum()),
                "underserved_areas": int((df_display["policy_category"] == "Underserved area").sum()),
                "environmental_success": int((df_display["policy_category"] == "Environmental success").sum()),
                "insufficient_usage_data": int((df_display["policy_category"] == "Insufficient usage data").sum()),
            },

            "limitations": [
                "This is a single-trip level model-based estimate.",
                "This output does not prove causal effects.",
                "This output does not estimate the effect of adding amenities.",
                "The model result depends on the selected distance, purpose, age group, income group, and PC4 proxy.",
                "The comparison charts vary one dimension while holding the selected base profile constant.",
            ],
        }
        st.info(
            "Use this tab for behavioural model sensitivity. Use the Access tab when you want to test a physical amenity intervention. "
            "The two outputs should be interpreted together, not as a direct causal chain from amenities to usage."
        )



        show_usage_model_ai_assistant()

        