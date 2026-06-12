import pandas as pd

AMENITY_COLUMNS = {
    "Hospital": "hospital_score",
    "GP": "gp_score",
    "Primary school": "primary_school_score",
    "Secondary school": "secondary_school_score",
    "MBO/HBO/WO": "mbo_hbo_wo_score",
    "Supermarket": "supermarket_score",
}

AMENITY_WEIGHTS = {
    "hospital_score": 0.147,
    "gp_score": 0.147,
    "primary_school_score": 0.150,
    "secondary_school_score": 0.150,
    "mbo_hbo_wo_score": 0.112,
    "supermarket_score": 0.294,
}

CATEGORY_EXPLANATIONS = {
    "Environmental success": {
        "diagnosis": "High access and high active-transport usage.",
        "policy_logic": "Maintain current conditions and use this wijk as a benchmark.",
        "best_action": "Protect cycling quality and avoid car-priority redesigns.",
    },
    "Policy opportunity": {
        "diagnosis": "High access but low active-transport usage.",
        "policy_logic": "This is probably not mainly an amenity shortage. The problem is more likely behavioural, infrastructural, or car-dependency related.",
        "best_action": "Prioritise cycling comfort, route safety, traffic calming, parking policy, and behaviour measures before adding amenities.",
    },
    "Underserved area": {
        "diagnosis": "Low access and low active-transport usage.",
        "policy_logic": "This wijk may have a genuine accessibility deficit, so access-side interventions are relevant.",
        "best_action": "Improve the weakest amenity and combine this with direct/safe cycling routes.",
    },
    "Behavioural strength despite lower access": {
        "diagnosis": "Lower access but relatively high active-transport usage.",
        "policy_logic": "Residents already use active transport despite weaker measured access. This wijk can reveal what works locally.",
        "best_action": "Maintain active-mobility conditions and only add amenities where there is a clear equity gap.",
    },
    "Insufficient usage data": {
        "diagnosis": "Usage data is too limited for a strong behavioural conclusion.",
        "policy_logic": "Use access indicators for screening, but avoid strong claims about behaviour.",
        "best_action": "Collect more local mobility evidence before selecting major interventions.",
    },
}


def get_weakest_amenity(row):
    scores = {label: row.get(col) for label, col in AMENITY_COLUMNS.items()}
    scores = {k: v for k, v in scores.items() if pd.notna(v)}
    if not scores:
        return "Unknown", None, None
    label = min(scores, key=scores.get)
    return label, AMENITY_COLUMNS[label], scores[label]


def classify_priority(row):
    category = row.get("policy_category", "Unknown")
    gap = row.get("access_usage_gap", 0)
    usage = row.get("usage_score", None)
    reliable = bool(row.get("reliable", False))

    if not reliable or pd.isna(usage):
        return "Low confidence", 0
    if category == "Underserved area":
        return "High priority: access + behaviour", 100 + max(gap, 0)
    if category == "Policy opportunity":
        return "High priority: behaviour/infrastructure", 80 + max(gap, 0)
    if category == "Behavioural strength despite lower access":
        return "Learning case", 40
    if category == "Environmental success":
        return "Maintain", 20
    return "Review", 10


def make_diagnosis(row):
    category = row.get("policy_category", "Unknown")
    info = CATEGORY_EXPLANATIONS.get(category, {
        "diagnosis": "No predefined diagnosis available.",
        "policy_logic": "Review the underlying indicators before making a decision.",
        "best_action": "Use as exploratory evidence only.",
    })
    weakest_label, _, weakest_score = get_weakest_amenity(row)
    priority_label, priority_score = classify_priority(row)

    return {
        "category": category,
        "diagnosis": info["diagnosis"],
        "policy_logic": info["policy_logic"],
        "best_action": info["best_action"],
        "weakest_amenity": weakest_label,
        "weakest_amenity_score": weakest_score,
        "priority_label": priority_label,
        "priority_score": priority_score,
    }


def intervention_fit(row, scenario_mode, intervention_label):
    category = row.get("policy_category", "Unknown")

    if scenario_mode == "Access-side intervention":
        if category == "Underserved area":
            return "High", "This intervention fits because the wijk has low access and low usage."
        if category == "Policy opportunity":
            return "Low/medium", "Be careful: this wijk already has relatively high access, so extra amenities may not address the main barrier."
        if category == "Environmental success":
            return "Low", "This is already a success case; maintenance is more relevant than new access investment."
        return "Medium", "This may help access, but the usage effect remains uncertain."

    if scenario_mode == "Behaviour-side scenario":
        if category == "Policy opportunity":
            return "High", "This fits because the wijk has access but weak conversion into active-transport usage."
        if category == "Underserved area":
            return "Medium/high", "This can help, but should be combined with access improvements."
        if category == "Environmental success":
            return "Medium", "Useful as a sensitivity check, but not a priority intervention area."
        return "Medium", "Useful for exploring behavioural potential."

    return "Unknown", "No scenario mode selected."
