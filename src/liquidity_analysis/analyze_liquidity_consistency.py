
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "liquidity"

ANNUAL_INPUT = (
    REPORT_DIR / "ordinary_share_annual_trading_intensity.csv"
)

CLASSIFICATION_INPUT = (
    REPORT_DIR / "ordinary_share_liquidity_classification.csv"
)

STOCK_OUTPUT = (
    REPORT_DIR / "ordinary_share_liquidity_consistency.csv"
)

ANNUAL_OUTPUT = (
    REPORT_DIR / "ordinary_share_annual_liquidity_consistency.csv"
)


# ============================================================
# 2. ANALYSIS THRESHOLDS
# ============================================================

# Annual volume coverage required before assessing
# a particular year's liquidity.
MIN_ANNUAL_VOLUME_COVERAGE = 80.0

# Activity-rate thresholds from the existing
# ordinary-share liquidity classification.
LIQUID_ACTIVITY_THRESHOLD = 70.0
MODERATE_ACTIVITY_THRESHOLD = 30.0

# Percentage of comparable years that must match the
# overall classification to be considered mostly consistent.
CONSISTENCY_MATCH_THRESHOLD = 80.0


# ============================================================
# 3. LOAD INPUT REPORTS
# ============================================================

print("=" * 75)
print("HISTORICAL ORDINARY-SHARE LIQUIDITY CONSISTENCY ANALYSIS")
print("=" * 75)

print("\nLoading annual trading-intensity report...")

annual = pd.read_csv(ANNUAL_INPUT)

print("Loading overall liquidity classification report...")

classification = pd.read_csv(CLASSIFICATION_INPUT)


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

annual_required_columns = [
    "code",
    "year",
    "observed_sessions",
    "active_volume_days",
    "zero_volume_days",
    "missing_volume_days",
    "known_volume_sessions",
    "volume_coverage_pct",
    "trading_activity_rate_pct",
    "name",
    "liquidity_class",
]

classification_required_columns = [
    "code",
    "name",
    "observed_sessions",
    "observed_years",
    "known_volume_sessions",
    "volume_data_coverage_pct",
    "trading_activity_rate_pct",
    "liquidity_class",
]

missing_annual_columns = [
    column
    for column in annual_required_columns
    if column not in annual.columns
]

missing_classification_columns = [
    column
    for column in classification_required_columns
    if column not in classification.columns
]

if missing_annual_columns:
    raise ValueError(
        "Missing columns in annual trading-intensity report: "
        f"{missing_annual_columns}"
    )

if missing_classification_columns:
    raise ValueError(
        "Missing columns in overall classification report: "
        f"{missing_classification_columns}"
    )


# ============================================================
# 5. STANDARDIZE AND VALIDATE IDENTIFIERS
# ============================================================

print("\nValidating stock identifiers and annual records...")

annual["code"] = annual["code"].astype(str).str.strip()

classification["code"] = (
    classification["code"].astype(str).str.strip()
)

annual["name"] = annual["name"].astype(str).str.strip()

classification["name"] = (
    classification["name"].astype(str).str.strip()
)

if annual["code"].isna().any() or (annual["code"] == "").any():
    raise ValueError("Missing stock codes in annual report.")

if classification["code"].isna().any() or (
    classification["code"] == ""
).any():
    raise ValueError("Missing stock codes in classification report.")

if classification["code"].duplicated().any():
    raise ValueError(
        "Duplicate stock codes in overall classification report."
    )

if annual.duplicated(["code", "year"]).any():
    raise ValueError(
        "Duplicate stock/year combinations in annual report."
    )

annual["year"] = pd.to_numeric(
    annual["year"],
    errors="coerce",
)

if annual["year"].isna().any():
    raise ValueError("Invalid year values in annual report.")

annual["year"] = annual["year"].astype(int)



# ============================================================
# 6. VALIDATE ANNUAL NUMERIC VALUES
# ============================================================

print("Validating annual liquidity measurements...")

# Session counts must always contain valid numerical values.

annual_count_columns = [
    "observed_sessions",
    "active_volume_days",
    "zero_volume_days",
    "missing_volume_days",
    "known_volume_sessions",
]

for column in annual_count_columns:

    annual[column] = pd.to_numeric(
        annual[column],
        errors="coerce",
    )

    if annual[column].isna().any():

        raise ValueError(
            f"Missing or invalid values found in {column}."
        )


# Volume coverage must also always be available.

annual["volume_coverage_pct"] = pd.to_numeric(
    annual["volume_coverage_pct"],
    errors="coerce",
)

if annual["volume_coverage_pct"].isna().any():

    raise ValueError(
        "Missing or invalid annual volume coverage values."
    )


# Trading activity rate can legitimately be missing when
# there are zero known-volume sessions.
#
# However, it must be present when known-volume sessions exist.

original_activity = annual["trading_activity_rate_pct"].copy()

annual["trading_activity_rate_pct"] = pd.to_numeric(
    annual["trading_activity_rate_pct"],
    errors="coerce",
)

# Detect non-numeric values separately from legitimate missing values.

invalid_activity_values = (
    original_activity.notna()
    & annual["trading_activity_rate_pct"].isna()
)

if invalid_activity_values.any():

    raise ValueError(
        "Non-numeric trading activity rates found."
    )


# A missing activity rate is acceptable only when
# there are no known-volume sessions.

no_known_volume = (
    annual["known_volume_sessions"] == 0
)

unexpected_missing_activity = (
    annual["trading_activity_rate_pct"].isna()
    & ~no_known_volume
)

if unexpected_missing_activity.any():

    raise ValueError(
        "Trading activity rate is missing despite "
        "the presence of known-volume sessions."
    )


# An activity rate should not exist when no volume
# observations are available.

unexpected_activity_value = (
    annual["trading_activity_rate_pct"].notna()
    & no_known_volume
)

if unexpected_activity_value.any():

    raise ValueError(
        "Trading activity rate exists despite zero "
        "known-volume sessions."
    )


# Validate non-negative session counts.

if (annual[annual_count_columns] < 0).any().any():

    raise ValueError(
        "Negative session counts found in annual report."
    )


# Validate the percentage ranges.

if (
    (annual["volume_coverage_pct"] < 0)
    | (annual["volume_coverage_pct"] > 100)
).any():

    raise ValueError(
        "Annual volume coverage percentages are outside 0-100."
    )

valid_activity_values = annual[
    "trading_activity_rate_pct"
].dropna()

if (
    (valid_activity_values < 0)
    | (valid_activity_values > 100)
).any():

    raise ValueError(
        "Annual trading activity rates are outside 0-100."
    )


# Confirm that each year's session counts reconcile.

if (
    annual["active_volume_days"]
    + annual["zero_volume_days"]
    + annual["missing_volume_days"]
    != annual["observed_sessions"]
).any():

    raise ValueError(
        "Annual session counts do not reconcile."
    )


# Confirm that known-volume sessions reconcile.

if (
    annual["active_volume_days"]
    + annual["zero_volume_days"]
    != annual["known_volume_sessions"]
).any():

    raise ValueError(
        "Annual known-volume session counts do not reconcile."
    )


# ============================================================
# 7. VALIDATE ANNUAL COVERAGE AND ACTIVITY RATES
# ============================================================

calculated_coverage = (
    annual["known_volume_sessions"]
    / annual["observed_sessions"]
    * 100
)

coverage_difference = (
    annual["volume_coverage_pct"] - calculated_coverage
).abs()

if (coverage_difference > 0.1).any():

    raise ValueError(
        "Annual volume coverage percentages do not match "
        "the underlying session counts."
    )


calculated_activity = (
    annual["active_volume_days"]
    / annual["known_volume_sessions"].where(
        annual["known_volume_sessions"] > 0
    )
    * 100
)

activity_difference = (
    annual["trading_activity_rate_pct"] - calculated_activity
).abs()

valid_activity = annual["known_volume_sessions"] > 0

if (activity_difference[valid_activity] > 0.1).any():

    raise ValueError(
        "Annual trading activity rates do not match "
        "the underlying session counts."
    )


# ============================================================
# 8. VALIDATE OVERALL CLASSIFICATIONS
# ============================================================

print("Checking overall liquidity classifications...")

valid_classes = {
    "Liquid",
    "Moderately Liquid",
    "Illiquid",
    "Insufficient Data",
}

classification["liquidity_class"] = (
    classification["liquidity_class"].astype(str).str.strip()
)

if not set(classification["liquidity_class"]).issubset(
    valid_classes
):

    raise ValueError(
        "Unexpected liquidity classification found."
    )

if classification["liquidity_class"].isna().any():

    raise ValueError(
        "Missing overall liquidity classifications found."
    )


# The annual input already contains the overall classification.
# We create a separate lookup from the final classification
# report and compare the two.
#
# We do NOT merge the classification report into annual again.
# Doing so would create duplicate liquidity_class columns.

overall_class_lookup = classification.set_index(
    "code"
)["liquidity_class"]

annual["overall_liquidity_class"] = annual["code"].map(
    overall_class_lookup
)

if annual["overall_liquidity_class"].isna().any():

    missing_codes = annual.loc[
        annual["overall_liquidity_class"].isna(),
        "code",
    ].unique().tolist()

    raise ValueError(
        "Some annual stock codes are missing from the "
        f"overall classification report: {missing_codes}"
    )


# Confirm that the class already in the annual report
# agrees with the final classification report.

annual["liquidity_class"] = (
    annual["liquidity_class"].astype(str).str.strip()
)

classification_mismatch = (
    annual["liquidity_class"]
    != annual["overall_liquidity_class"]
)

if classification_mismatch.any():

    mismatch_records = annual.loc[
        classification_mismatch,
        [
            "code",
            "year",
            "liquidity_class",
            "overall_liquidity_class",
        ],
    ]

    raise ValueError(
        "Annual report classifications do not agree with "
        "the final classification report:\n"
        f"{mismatch_records.to_string(index=False)}"
    )

# The independently verified overall classification is now
# retained in overall_liquidity_class.


# ============================================================
# 9. ASSESS ANNUAL VOLUME COVERAGE
# ============================================================

print("\nAssessing annual volume coverage...")

annual["adequate_coverage_year"] = (
    annual["volume_coverage_pct"]
    >= MIN_ANNUAL_VOLUME_COVERAGE
)

annual["coverage_assessment"] = annual[
    "adequate_coverage_year"
].map({
    True: "At least 80% coverage",
    False: "Below 80% coverage",
})


# ============================================================
# 10. ASSIGN ANNUAL LIQUIDITY CLASSIFICATIONS
# ============================================================

print("Classifying annual liquidity...")

# Start by treating every year as insufficient data.
#
# A year can receive a liquidity classification only when
# its volume coverage is at least 80%.

annual["annual_liquidity_class"] = "Insufficient Data"

adequate = annual["adequate_coverage_year"]

activity = annual["trading_activity_rate_pct"]

annual.loc[
    adequate & (activity >= LIQUID_ACTIVITY_THRESHOLD),
    "annual_liquidity_class",
] = "Liquid"

annual.loc[
    adequate
    & (activity >= MODERATE_ACTIVITY_THRESHOLD)
    & (activity < LIQUID_ACTIVITY_THRESHOLD),
    "annual_liquidity_class",
] = "Moderately Liquid"

annual.loc[
    adequate & (activity < MODERATE_ACTIVITY_THRESHOLD),
    "annual_liquidity_class",
] = "Illiquid"


# ============================================================
# 11. COMPARE ANNUAL CLASSIFICATION WITH OVERALL CLASSIFICATION
# ============================================================

print("Comparing annual and overall liquidity classifications...")

# A year is comparable only if:
#
# 1. Its volume coverage is at least 80%.
# 2. Its stock has an assessable overall classification.
#
# Stocks classified as Insufficient Data are not assigned
# a consistency percentage because their overall classification
# cannot reliably be compared with annual classifications.

annual["matches_overall_classification"] = pd.Series(
    pd.NA,
    index=annual.index,
    dtype="boolean",
)

comparable_year = (
    annual["adequate_coverage_year"]
    & (
        annual["overall_liquidity_class"]
        != "Insufficient Data"
    )
)

annual.loc[
    comparable_year,
    "matches_overall_classification",
] = (
    annual.loc[
        comparable_year,
        "annual_liquidity_class",
    ]
    == annual.loc[
        comparable_year,
        "overall_liquidity_class",
    ]
).astype("boolean")


def annual_comparison_assessment(row):

    if not row["adequate_coverage_year"]:

        return (
            "Excluded from consistency assessment - "
            "annual coverage below 80%"
        )

    if row["overall_liquidity_class"] == "Insufficient Data":

        return (
            "Not comparable - overall classification "
            "is Insufficient Data"
        )

    return "Compared with overall classification"


annual["consistency_assessment"] = annual.apply(
    annual_comparison_assessment,
    axis=1,
)


# ============================================================
# 12. CALCULATE OVERALL HISTORICAL CONSISTENCY
# ============================================================

print("\nCalculating stock-level historical consistency...")

# All years represented in the annual report.
annual_counts = (
    annual.groupby("code")
    .agg(
        years_in_annual_report=("year", "nunique"),
        adequately_covered_years=(
            "adequate_coverage_year",
            "sum",
        ),
        below_coverage_years=(
            "adequate_coverage_year",
            lambda values: (~values).sum(),
        ),
        first_year=("year", "min"),
        last_year=("year", "max"),
    )
    .reset_index()
)


# Only years with adequate annual coverage.
adequate_annual = annual[
    annual["adequate_coverage_year"]
].copy()


# Count the annual classifications among adequately
# covered years.
annual_class_counts = (
    adequate_annual.groupby(
        ["code", "annual_liquidity_class"]
    )
    .size()
    .unstack(fill_value=0)
)

annual_class_counts = annual_class_counts.reindex(
    columns=[
        "Liquid",
        "Moderately Liquid",
        "Illiquid",
    ],
    fill_value=0,
)

annual_class_counts = annual_class_counts.rename(
    columns={
        "Liquid": "annual_liquid_years",
        "Moderately Liquid": "annual_moderately_liquid_years",
        "Illiquid": "annual_illiquid_years",
    }
).reset_index()


# Calculate the dominant annual class.
#
# If two or more classifications have the same highest count,
# the result is reported as Mixed instead of selecting one
# arbitrarily.

def get_dominant_annual_class(group):

    counts = group["annual_liquidity_class"].value_counts()

    if counts.empty:
        return "Not assessable"

    highest_count = counts.max()

    winners = counts[counts == highest_count].index.tolist()

    if len(winners) > 1:
        return "Mixed"

    return winners[0]


dominant_classes = (
    adequate_annual.groupby("code")
    .apply(
        get_dominant_annual_class,
        include_groups=False,
    )
    .rename("dominant_annual_liquidity_class")
    .reset_index()
)


# Only comparable years are used in the consistency percentage.
comparable_annual = annual[
    annual["matches_overall_classification"].notna()
].copy()

consistency_metrics = (
    comparable_annual.groupby("code")
    .agg(
        years_compared=(
            "matches_overall_classification",
            "count",
        ),
        years_matching_overall_classification=(
            "matches_overall_classification",
            "sum",
        ),
        historical_consistency_pct=(
            "matches_overall_classification",
            "mean",
        ),
    )
    .reset_index()
)

consistency_metrics[
    "historical_consistency_pct"
] *= 100


# ============================================================
# 13. BUILD STOCK-LEVEL CONSISTENCY REPORT
# ============================================================

print("Building the overall consistency report...")

# Rename the existing classification column so it is clear
# that this is the final full-history classification.

stock_profile = classification.rename(
    columns={
        "liquidity_class": "overall_liquidity_class",
        "volume_data_coverage_pct": "overall_volume_coverage_pct",
        "trading_activity_rate_pct": "overall_trading_activity_rate_pct",
    }
).copy()


# Add the annual metrics.
stock_profile = stock_profile.merge(
    annual_counts,
    on="code",
    how="left",
    validate="one_to_one",
)

stock_profile = stock_profile.merge(
    annual_class_counts,
    on="code",
    how="left",
    validate="one_to_one",
)

stock_profile = stock_profile.merge(
    dominant_classes,
    on="code",
    how="left",
    validate="one_to_one",
)

stock_profile = stock_profile.merge(
    consistency_metrics,
    on="code",
    how="left",
    validate="one_to_one",
)


# Fill missing annual counts with zero.
count_columns = [
    "years_in_annual_report",
    "adequately_covered_years",
    "below_coverage_years",
    "annual_liquid_years",
    "annual_moderately_liquid_years",
    "annual_illiquid_years",
    "years_compared",
    "years_matching_overall_classification",
]

for column in count_columns:

    if column in stock_profile.columns:

        stock_profile[column] = (
            stock_profile[column]
            .fillna(0)
            .astype(int)
        )


# Stocks without adequate annual observations have
# no dominant annual liquidity class.
stock_profile["dominant_annual_liquidity_class"] = (
    stock_profile["dominant_annual_liquidity_class"]
    .fillna("Not assessable")
)


# ============================================================
# 14. ASSIGN HISTORICAL CONSISTENCY STATUS
# ============================================================

def classify_consistency(row):

    overall_class = row["overall_liquidity_class"]

    adequate_years = row["adequately_covered_years"]

    years_compared = row["years_compared"]

    consistency_pct = row["historical_consistency_pct"]

    if overall_class == "Insufficient Data":

        return "Not assessable - overall insufficient data"

    if adequate_years == 0:

        return "Not assessable - no adequate-coverage years"

    # At least two adequately covered years are required
    # before making a historical consistency judgement.
    if years_compared < 2:

        return "Limited history - fewer than 2 comparable years"

    if pd.isna(consistency_pct):

        return "Not assessable - no comparable years"

    if consistency_pct == 100:

        return "Consistent"

    if consistency_pct >= CONSISTENCY_MATCH_THRESHOLD:

        return "Mostly consistent"

    return "Inconsistent"


stock_profile["historical_consistency_status"] = (
    stock_profile.apply(
        classify_consistency,
        axis=1,
    )
)


# ============================================================
# 15. ORDER STOCK-LEVEL REPORT
# ============================================================

class_order = {
    "Liquid": 1,
    "Moderately Liquid": 2,
    "Illiquid": 3,
    "Insufficient Data": 4,
}

stock_profile["sort_order"] = (
    stock_profile["overall_liquidity_class"]
    .map(class_order)
)

stock_profile = stock_profile.sort_values(
    [
        "sort_order",
        "historical_consistency_pct",
        "code",
    ],
    ascending=[True, False, True],
    na_position="last",
).drop(
    columns=["sort_order"]
).reset_index(drop=True)


# ============================================================
# 16. PREPARE ANNUAL REPORT
# ============================================================

print("Preparing the annual consistency report...")

annual_output_columns = [
    "code",
    "name",
    "year",
    "observed_sessions",
    "active_volume_days",
    "zero_volume_days",
    "missing_volume_days",
    "known_volume_sessions",
    "volume_coverage_pct",
    "trading_activity_rate_pct",
    "adequate_coverage_year",
    "coverage_assessment",
    "annual_liquidity_class",
    "overall_liquidity_class",
    "matches_overall_classification",
    "consistency_assessment",
]

annual_profile = annual[
    annual_output_columns
].copy()

annual_profile = annual_profile.sort_values(
    ["code", "year"]
).reset_index(drop=True)


# ============================================================
# 17. SAVE BOTH REPORTS
# ============================================================

print("\nSaving consistency reports...")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

stock_profile.to_csv(
    STOCK_OUTPUT,
    index=False,
)

annual_profile.to_csv(
    ANNUAL_OUTPUT,
    index=False,
)


# ============================================================
# 18. DISPLAY OVERALL CLASSIFICATION SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("OVERALL LIQUIDITY CLASSIFICATION")
print("=" * 75)

overall_summary = (
    stock_profile.groupby("overall_liquidity_class")
    .agg(
        instruments=("code", "count"),
        median_adequate_years=("adequately_covered_years", "median"),
    )
    .reset_index()
)

print(
    overall_summary.to_string(index=False)
)


# ============================================================
# 19. DISPLAY HISTORICAL CONSISTENCY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("HISTORICAL LIQUIDITY CONSISTENCY SUMMARY")
print("=" * 75)

consistency_summary = (
    stock_profile.groupby("historical_consistency_status")
    .agg(
        instruments=("code", "count"),
        median_consistency_pct=("historical_consistency_pct", "median"),
        median_comparable_years=("years_compared", "median"),
    )
    .reset_index()
)

print(
    consistency_summary.to_string(index=False)
)


# ============================================================
# 20. DISPLAY ANNUAL LIQUIDITY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("ANNUAL LIQUIDITY CLASSIFICATION SUMMARY")
print("=" * 75)

annual_summary = (
    annual_profile.groupby("annual_liquidity_class")
    .agg(
        stock_year_records=("code", "count"),
        different_stocks=("code", "nunique"),
    )
    .reset_index()
)

print(
    annual_summary.to_string(index=False)
)


# ============================================================
# 21. DISPLAY STOCKS WITH INCONSISTENT LIQUIDITY
# ============================================================

print("\n" + "=" * 75)
print("STOCKS WITH INCONSISTENT HISTORICAL LIQUIDITY")
print("=" * 75)

inconsistent_stocks = stock_profile[
    stock_profile["historical_consistency_status"]
    == "Inconsistent"
]

if inconsistent_stocks.empty:

    print("No stocks were classified as historically inconsistent.")

else:

    display_columns = [
        "code",
        "name",
        "overall_liquidity_class",
        "adequately_covered_years",
        "years_matching_overall_classification",
        "historical_consistency_pct",
        "dominant_annual_liquidity_class",
        "historical_consistency_status",
    ]

    print(
        inconsistent_stocks[display_columns]
        .to_string(index=False)
    )


# ============================================================
# 22. VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print(
    f"Overall classified stocks: {len(stock_profile)}"
)

print(
    f"Annual stock/year records: {len(annual_profile)}"
)

print(
    "Stocks with adequate annual history: "
    f"{(stock_profile['adequately_covered_years'] > 0).sum()}"
)

print(
    "Stocks with at least 2 comparable years: "
    f"{(stock_profile['years_compared'] >= 2).sum()}"
)

print(
    "Duplicate stock/year records in annual report: "
    f"{annual_profile.duplicated(['code', 'year']).sum()}"
)

if len(stock_profile) != len(classification):

    raise ValueError(
        "Stock-level consistency report does not match "
        "the overall classification count."
    )

if annual_profile.duplicated(["code", "year"]).any():

    raise ValueError(
        "Duplicate stock/year records found in final annual report."
    )

if stock_profile["code"].duplicated().any():

    raise ValueError(
        "Duplicate stock codes found in final stock report."
    )

if stock_profile["overall_liquidity_class"].isna().any():

    raise ValueError(
        "Some stocks have missing overall liquidity classifications."
    )


# ============================================================
# 23. REPORT LOCATIONS AND FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("REPORTS SAVED")
print("=" * 75)

print(STOCK_OUTPUT)
print(ANNUAL_OUTPUT)

print("\nANALYSIS NOTES:")

print(
    "Annual liquidity classification requires at least "
    "80% annual volume coverage."
)

print(
    "Annual liquidity activity thresholds are 70% and 30%."
)

print(
    "Historical consistency is assessed only using "
    "adequately covered years."
)

print(
    "At least two comparable years are required for a "
    "consistency status judgement."
)

print(
    "Stocks classified as Insufficient Data are not "
    "treated as illiquid."
)

print(
    "Missing volume is not treated as zero volume."
)

print(
    "The original master dataset and existing liquidity "
    "classification reports have not been modified."
)

print("=" * 75)
