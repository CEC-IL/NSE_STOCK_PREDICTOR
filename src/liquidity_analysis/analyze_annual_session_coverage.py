
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "liquidity"

SESSION_FILE = (
    REPORT_DIR / "daily_liquidity_sessions.csv"
)

CLASSIFICATION_FILE = (
    REPORT_DIR / "ordinary_share_liquidity_classification.csv"
)

MARKET_CALENDAR_OUTPUT = (
    REPORT_DIR / "market_session_reference_by_year.csv"
)

ANNUAL_OUTPUT = (
    REPORT_DIR / "ordinary_share_annual_session_coverage.csv"
)

STOCK_OUTPUT = (
    REPORT_DIR / "ordinary_share_session_coverage_summary.csv"
)


# ============================================================
# 2. DIAGNOSTIC THRESHOLD
# ============================================================

# This is a reporting threshold only.
# It does NOT change the existing liquidity classifications.

BROAD_FULL_YEAR_COVERAGE = 80.0

BROAD_WITHIN_SPAN_COVERAGE = 80.0


# ============================================================
# 3. LOAD INPUT FILES
# ============================================================

print("=" * 75)
print("ORDINARY-SHARE ANNUAL MARKET-SESSION COVERAGE ANALYSIS")
print("=" * 75)

print("\nLoading daily liquidity sessions...")

sessions = pd.read_csv(SESSION_FILE)

print("Loading final ordinary-share liquidity classifications...")

classification = pd.read_csv(CLASSIFICATION_FILE)


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required_session_columns = [
    "date",
    "code",
]

required_classification_columns = [
    "code",
    "name",
    "liquidity_class",
]

missing_session_columns = [
    column
    for column in required_session_columns
    if column not in sessions.columns
]

missing_classification_columns = [
    column
    for column in required_classification_columns
    if column not in classification.columns
]

if missing_session_columns:
    raise ValueError(
        "Missing columns in daily liquidity sessions: "
        f"{missing_session_columns}"
    )

if missing_classification_columns:
    raise ValueError(
        "Missing columns in classification report: "
        f"{missing_classification_columns}"
    )


# ============================================================
# 5. STANDARDIZE IDENTIFIERS AND DATES
# ============================================================

print("\nStandardizing dates and stock codes...")

sessions["date"] = pd.to_datetime(
    sessions["date"],
    errors="coerce",
)

sessions["code"] = (
    sessions["code"].astype("string").str.strip()
)

classification["code"] = (
    classification["code"].astype("string").str.strip()
)

classification["name"] = (
    classification["name"].astype("string").str.strip()
)

if sessions["date"].isna().any():
    raise ValueError(
        "Invalid dates found in daily liquidity sessions."
    )

if sessions["code"].isna().any() or sessions["code"].eq("").any():
    raise ValueError(
        "Missing stock codes found in daily liquidity sessions."
    )

if (
    classification["code"].isna().any()
    or classification["code"].eq("").any()
):
    raise ValueError(
        "Missing stock codes found in classification report."
    )

if classification["code"].duplicated().any():
    raise ValueError(
        "Duplicate stock codes found in classification report."
    )

if sessions.duplicated(["code", "date"]).any():
    raise ValueError(
        "Repeated stock/date records found in daily liquidity sessions."
    )


# ============================================================
# 6. CREATE MARKET-SESSION REFERENCE CALENDAR
# ============================================================

print("\nBuilding the observed market-session reference calendar...")

# Use all instrument types in daily_liquidity_sessions.csv
# to construct the reference dates.
#
# A date is treated as an observed market session when at
# least one instrument has a record on that date.
#
# This is a dataset-derived proxy, not an official NSE calendar.

market_calendar = pd.DataFrame({
    "date": sorted(sessions["date"].unique())
})

market_calendar["year"] = (
    market_calendar["date"].dt.year
)

market_calendar_summary = (
    market_calendar.groupby("year")
    .agg(
        market_sessions=("date", "nunique"),
        first_market_date=("date", "min"),
        last_market_date=("date", "max"),
    )
    .reset_index()
)

market_dates_by_year = {
    int(year): group["date"].sort_values().tolist()
    for year, group in market_calendar.groupby("year")
}

print(
    f"Unique market dates: {len(market_calendar):,}"
)

print(
    f"Reference period: "
    f"{market_calendar['date'].min().date()} to "
    f"{market_calendar['date'].max().date()}"
)

print(
    f"Calendar years: {market_calendar['year'].nunique()}"
)


# ============================================================
# 7. SELECT ORDINARY-SHARE CANDIDATES
# ============================================================

print("\nSelecting ordinary-share candidates...")

ordinary_codes = set(
    classification["code"].astype(str)
)

ordinary_sessions = sessions[
    sessions["code"].isin(ordinary_codes)
].copy()

ordinary_sessions["year"] = (
    ordinary_sessions["date"].dt.year
)

missing_stock_codes = (
    ordinary_codes
    - set(ordinary_sessions["code"].unique())
)

if missing_stock_codes:

    raise ValueError(
        "Some classified ordinary shares have no records "
        "in daily liquidity sessions: "
        f"{sorted(missing_stock_codes)}"
    )

print(
    f"Ordinary-share candidates: {len(ordinary_codes)}"
)

print(
    f"Ordinary-share stock/date records: "
    f"{len(ordinary_sessions):,}"
)


# ============================================================
# 8. CALCULATE ANNUAL SESSION COVERAGE
# ============================================================

print("\nCalculating annual session coverage by stock...")

annual_rows = []

# Group records by stock for efficient annual analysis.

stock_groups = {
    code: group.sort_values("date")
    for code, group in ordinary_sessions.groupby("code")
}

for code in sorted(ordinary_codes):

    stock_data = stock_groups[code]

    first_stock_date = stock_data["date"].min()
    last_stock_date = stock_data["date"].max()

    first_year = first_stock_date.year
    last_year = last_stock_date.year

    # Include every calendar year from the first to the
    # last recorded year, including years with no records.

    stock_year_groups = {
        int(year): group
        for year, group in stock_data.groupby("year")
    }

    for year in range(first_year, last_year + 1):

        market_dates = market_dates_by_year.get(
            year,
            [],
        )

        total_market_sessions = len(market_dates)

        year_stock_data = stock_year_groups.get(
            year
        )

        if year_stock_data is None:

            observed_sessions = 0
            first_observation_date = pd.NaT
            last_observation_date = pd.NaT

            expected_within_span = 0
            missing_within_span = 0

            full_year_coverage_pct = 0.0
            within_span_coverage_pct = pd.NA

            assessment = (
                "No observations in year - investigate "
                "listing, suspension, delisting, or source gap"
            )

        else:

            observed_dates = sorted(
                year_stock_data["date"].unique()
            )

            observed_sessions = len(observed_dates)

            first_observation_date = observed_dates[0]
            last_observation_date = observed_dates[-1]

            # Count all market-reference dates between
            # the stock's first and last observation in
            # this particular year.

            expected_dates_within_span = [
                date
                for date in market_dates
                if (
                    first_observation_date
                    <= date
                    <= last_observation_date
                )
            ]

            expected_within_span = len(
                expected_dates_within_span
            )

            missing_within_span = (
                expected_within_span - observed_sessions
            )

            if expected_within_span == 0:

                raise ValueError(
                    f"No market sessions found within the "
                    f"observed span for {code}, {year}."
                )

            if missing_within_span < 0:

                raise ValueError(
                    f"Observed sessions exceed expected "
                    f"sessions for {code}, {year}."
                )

            full_year_coverage_pct = (
                observed_sessions
                / total_market_sessions
                * 100
            )

            within_span_coverage_pct = (
                observed_sessions
                / expected_within_span
                * 100
            )

            if (
                full_year_coverage_pct
                >= BROAD_FULL_YEAR_COVERAGE
            ):

                assessment = "Broad full-year representation"

            elif (
                within_span_coverage_pct
                >= BROAD_WITHIN_SPAN_COVERAGE
            ):

                assessment = (
                    "Partial-year history with good "
                    "within-span coverage"
                )

            else:

                assessment = (
                    "Potential gaps within observed span"
                )

        annual_rows.append({

            "code": code,

            "year": year,

            "market_sessions_in_year": (
                total_market_sessions
            ),

            "observed_stock_sessions": (
                observed_sessions
            ),

            "first_observation_date": (
                first_observation_date
            ),

            "last_observation_date": (
                last_observation_date
            ),

            "full_year_session_coverage_pct": (
                full_year_coverage_pct
            ),

            "expected_market_sessions_within_span": (
                expected_within_span
            ),

            "missing_market_sessions_within_span": (
                missing_within_span
            ),

            "within_span_session_coverage_pct": (
                within_span_coverage_pct
            ),

            "session_coverage_assessment": (
                assessment
            ),
        })


annual_coverage = pd.DataFrame(annual_rows)


# ============================================================
# 9. ADD STOCK NAMES AND OVERALL LIQUIDITY CLASS
# ============================================================

print("Adding stock names and liquidity classifications...")

classification_lookup = classification[
    [
        "code",
        "name",
        "liquidity_class",
    ]
].copy()

annual_coverage = annual_coverage.merge(
    classification_lookup,
    on="code",
    how="left",
    validate="many_to_one",
)

if annual_coverage["liquidity_class"].isna().any():

    raise ValueError(
        "Some annual records have no overall liquidity class."
    )

annual_coverage = annual_coverage.sort_values(
    ["code", "year"]
).reset_index(drop=True)


# ============================================================
# 10. BUILD STOCK-LEVEL COVERAGE SUMMARY
# ============================================================

print("Building stock-level session coverage summaries...")

stock_summary_rows = []

for code, group in annual_coverage.groupby("code"):

    observed_years = group[
        group["observed_stock_sessions"] > 0
    ]

    no_observation_years = group[
        group["observed_stock_sessions"] == 0
    ]

    full_year_count = (
        observed_years[
            observed_years["full_year_session_coverage_pct"]
            >= BROAD_FULL_YEAR_COVERAGE
        ]
    )

    good_within_span_count = (
        observed_years[
            observed_years["within_span_session_coverage_pct"]
            >= BROAD_WITHIN_SPAN_COVERAGE
        ]
    )

    potential_gap_years = (
        observed_years[
            observed_years["session_coverage_assessment"]
            == "Potential gaps within observed span"
        ]
    )

    stock_summary_rows.append({

        "code": code,

        "name": group["name"].iloc[0],

        "liquidity_class": (
            group["liquidity_class"].iloc[0]
        ),

        "first_observation_date": (
            observed_years["first_observation_date"].min()
        ),

        "last_observation_date": (
            observed_years["last_observation_date"].max()
        ),

        "calendar_years_in_observed_history": len(group),

        "years_with_observations": len(observed_years),

        "years_with_no_observations": len(
            no_observation_years
        ),

        "years_with_at_least_80pct_full_year_coverage": (
            len(full_year_count)
        ),

        "years_with_at_least_80pct_within_span_coverage": (
            len(good_within_span_count)
        ),

        "years_with_potential_within_span_gaps": (
            len(potential_gap_years)
        ),

        "median_full_year_session_coverage_pct": (
            observed_years[
                "full_year_session_coverage_pct"
            ].median()
        ),

        "median_within_span_session_coverage_pct": (
            observed_years[
                "within_span_session_coverage_pct"
            ].median()
        ),
    })


stock_coverage_summary = pd.DataFrame(
    stock_summary_rows
)


# ============================================================
# 11. DISPLAY MARKET-SESSION REFERENCE
# ============================================================

print("\n" + "=" * 75)
print("MARKET-SESSION REFERENCE BY YEAR")
print("=" * 75)

print(
    market_calendar_summary.to_string(
        index=False
    )
)


# ============================================================
# 12. DISPLAY ANNUAL COVERAGE ASSESSMENT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("ANNUAL SESSION COVERAGE ASSESSMENT")
print("=" * 75)

assessment_summary = (
    annual_coverage.groupby(
        "session_coverage_assessment"
    )
    .agg(
        stock_year_records=("code", "size"),
        different_stocks=("code", "nunique"),
    )
    .reset_index()
)

print(
    assessment_summary.to_string(
        index=False
    )
)


# ============================================================
# 13. DISPLAY STOCKS WITH NO OBSERVATIONS IN INTERMEDIATE YEARS
# ============================================================

print("\n" + "=" * 75)
print("STOCKS WITH ENTIRE YEARS WITHOUT OBSERVATIONS")
print("=" * 75)

no_observation_report = annual_coverage[
    annual_coverage["observed_stock_sessions"] == 0
][
    [
        "code",
        "name",
        "year",
        "liquidity_class",
        "market_sessions_in_year",
        "session_coverage_assessment",
    ]
]

if no_observation_report.empty:

    print("No intermediate calendar-year gaps detected.")

else:

    print(
        no_observation_report.to_string(
            index=False
        )
    )


# ============================================================
# 14. DISPLAY LOW WITHIN-SPAN COVERAGE
# ============================================================

print("\n" + "=" * 75)
print("POTENTIAL GAPS WITHIN OBSERVED STOCK HISTORY")
print("=" * 75)

potential_gaps = annual_coverage[
    annual_coverage["session_coverage_assessment"]
    == "Potential gaps within observed span"
]

if potential_gaps.empty:

    print("No potential within-span gaps detected.")

else:

    display_columns = [
        "code",
        "name",
        "year",
        "observed_stock_sessions",
        "expected_market_sessions_within_span",
        "missing_market_sessions_within_span",
        "full_year_session_coverage_pct",
        "within_span_session_coverage_pct",
    ]

    print(
        potential_gaps[display_columns]
        .sort_values(
            "within_span_session_coverage_pct"
        )
        .to_string(index=False)
    )


# ============================================================
# 15. DISPLAY STOCK-LEVEL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("STOCK-LEVEL SESSION COVERAGE SUMMARY")
print("=" * 75)

print(
    stock_coverage_summary[
        [
            "code",
            "liquidity_class",
            "years_with_observations",
            "years_with_no_observations",
            "years_with_at_least_80pct_full_year_coverage",
            "years_with_potential_within_span_gaps",
            "median_full_year_session_coverage_pct",
            "median_within_span_session_coverage_pct",
        ]
    ]
    .sort_values(
        "median_full_year_session_coverage_pct",
        na_position="first",
    )
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 16. SAVE REPORTS
# ============================================================

print("\nSaving annual session coverage reports...")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

market_calendar_summary.to_csv(
    MARKET_CALENDAR_OUTPUT,
    index=False,
)

annual_coverage.to_csv(
    ANNUAL_OUTPUT,
    index=False,
)

stock_coverage_summary.to_csv(
    STOCK_OUTPUT,
    index=False,
)


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print(
    f"Ordinary-share candidates: "
    f"{len(stock_coverage_summary)}"
)

print(
    f"Annual stock/year records: "
    f"{len(annual_coverage)}"
)

print(
    f"Unique market-session dates: "
    f"{len(market_calendar)}"
)

print(
    "Duplicate stock/year records: "
    f"{annual_coverage.duplicated(['code', 'year']).sum()}"
)

print(
    "Stocks with intermediate years without observations: "
    f"{(stock_coverage_summary['years_with_no_observations'] > 0).sum()}"
)

if len(stock_coverage_summary) != len(classification):

    raise ValueError(
        "Stock-level summary does not match "
        "the ordinary-share classification count."
    )

if annual_coverage.duplicated(["code", "year"]).any():

    raise ValueError(
        "Duplicate stock/year records found."
    )

if annual_coverage["market_sessions_in_year"].le(0).any():

    raise ValueError(
        "A year has no market-session reference dates."
    )

if (
    annual_coverage["observed_stock_sessions"]
    > annual_coverage["market_sessions_in_year"]
).any():

    raise ValueError(
        "A stock has more observed sessions than "
        "the market reference calendar."
    )


# ============================================================
# 18. REPORT LOCATIONS AND FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("REPORTS SAVED")
print("=" * 75)

print(MARKET_CALENDAR_OUTPUT)
print(ANNUAL_OUTPUT)
print(STOCK_OUTPUT)

print("\nIMPORTANT NOTES:")

print(
    "The market-session reference is derived from "
    "unique dates in daily_liquidity_sessions.csv."
)

print(
    "It is an observed-market-session proxy, not an "
    "independently verified official NSE calendar."
)

print(
    "Full-year coverage and within-span coverage "
    "measure different aspects of data representation."
)

print(
    "Years without observations are identified separately "
    "and are not automatically treated as data errors."
)

print(
    "The 80% diagnostic thresholds do not modify "
    "existing liquidity classifications."
)

print(
    "No original datasets or previous reports were modified."
)

print("=" * 75)
