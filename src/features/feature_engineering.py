# Feature Engineering Module

import pandas as pd


# Target column
TARGET_COLUMN = "major_incident_sla_breached"


# 21 Categorical Features
CATEGORICAL_FEATURES = [
    "affected_capability",
    "initial_priority",
    "customer_channel_impact",
    "blast_radius",
    "peak_trading_window_overlap",
    "vendor_saas_in_scope",
    "cloud_provider_status_degraded",
    "change_or_release_correlated_48h",
    "known_error_article_matched",
    "weekend_or_public_holiday_open",
    "automated_monitoring_alert_triggered",
    "third_party_api_dependency",
    "database_performance_incident_pattern",
    "resilience_test_passed_90d_for_system",
    "parallel_security_event_same_window",
    "status_comms_template_ready",
    "customer_error_rate_proxy_band",
    "analytics_etl_job_failure_cascade",
    "mobile_app_crash_rate_spike",
    "store_connectivity_partner_outage_overlap",
    "config_drift_detected_pre_incident"
]


# 5 Numerical Features
NUMERICAL_FEATURES = [
    "resolver_group_maturity_score_1_5",
    "concurrent_open_major_incidents_same_resolver_group",
    "log_error_spike_index_1_5",
    "aged_ticket_backlog_same_group_hours",
    "deployments_last_30d_same_service"
]


# Final 26 Features
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def prepare_features(data):

    """
    Separate input features, target, and incident dates.
    """

    data = data.copy()

    required_columns = (
        FEATURE_COLUMNS
        + [TARGET_COLUMN, "incident_open_date"]
    )

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Input features
    X = data[FEATURE_COLUMNS].copy()

    # Target variable
    y = data[TARGET_COLUMN].copy()

    # Preserve dates for chronological splitting
    dates = data["incident_open_date"].copy()

    print("Feature engineering completed successfully!")
    print("Input feature shape:", X.shape)
    print("Target shape:", y.shape)
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Numerical features:", len(NUMERICAL_FEATURES))

    return X, y, dates