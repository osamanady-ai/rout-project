"""Data loading, quality audit, and cleaning for the Bank Customer Transactions dataset."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


# Historical 2016 average exchange rate matching the transaction dates (Aug–Oct 2016)
INR_PER_USD = 67.2

REQUIRED_COLUMNS = [
    "TransactionID",
    "CustomerID",
    "CustomerDOB",
    "CustGender",
    "CustLocation",
    "CustAccountBalance",
    "TransactionDate",
    "TransactionTime",
    "TransactionAmount (INR)",
]


@dataclass
class CleaningAudit:
    """Structured audit log tracking every data cleaning decision."""

    source_file: str
    encoding_used: str
    raw_rows: int
    raw_columns: int
    exact_duplicates_removed: int
    missing_balance_rows: int
    non_positive_amount_rows: int
    negative_balance_rows: int
    invalid_date_rows: int
    sentinel_dob_rows: int
    missing_dob_rows: int
    out_of_range_age_rows: int
    missing_gender_filled: int
    missing_location_filled: int
    clean_rows: int
    clean_unique_customers: int
    clean_unique_transactions: int
    clean_unique_locations: int
    date_min: str
    date_max: str
    total_clean_amount: float
    retention_rate_pct: float
    steps: list

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_dataset_path(custom_path: str | Path | None = None) -> Path:
    """Locate bank_transactions.csv across standard project directories."""
    if custom_path is not None:
        candidate = Path(custom_path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"Dataset not found at '{candidate}'. See data/README.md for instructions."
        )

    project_root = Path(__file__).resolve().parent.parent
    candidates = [
        project_root / "bank_transactions.csv",
        project_root / "data" / "bank_transactions.csv",
        project_root / "data.csv",
    ]
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Banking transactions dataset not found locally. Checked: "
        + ", ".join(str(p) for p in candidates)
    )


def load_raw_data(path: str | Path | None = None) -> Tuple[pd.DataFrame, str, Path]:
    """Load the raw bank transactions CSV with safe encoding fallback."""
    dataset_path = resolve_dataset_path(path)
    last_error: Exception | None = None
    for encoding in ("utf-8", "ISO-8859-1", "cp1252"):
        try:
            df = pd.read_csv(dataset_path, encoding=encoding, low_memory=False)
            missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing_cols:
                raise ValueError(
                    f"Dataset at '{dataset_path}' is missing required columns: {missing_cols}"
                )
            return df, encoding, dataset_path
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Failed to decode '{dataset_path}'.") from last_error


def _parse_dob_and_age(dob_series: pd.Series, ref_year: int = 2016) -> Tuple[pd.Series, int, int, int]:
    """Parse DD/MM/YY banking DOB strings, fix 2-digit century pivot & 1800 sentinel."""
    raw = dob_series.astype("string").str.strip()
    missing_mask = raw.isna() | (raw == "")
    sentinel_mask = raw.fillna("").isin({"1/1/1800", "01/01/1800", "1/1/00"})

    parsed = pd.to_datetime(
        raw.where(~sentinel_mask & ~missing_mask),
        format="%d/%m/%y",
        errors="coerce",
    )
    # Fix century pivot: pandas parses 2-digit years 00-68 as 2000-2068
    future_mask = parsed.notna() & (parsed.dt.year > ref_year)
    if future_mask.any():
        parsed = parsed.where(~future_mask, parsed - pd.DateOffset(years=100))

    age = (ref_year - parsed.dt.year).astype("float")
    out_of_range_mask = age.notna() & ((age < 15) | (age > 100))
    age = age.mask(out_of_range_mask, np.nan)

    return age, int(sentinel_mask.sum()), int(missing_mask.sum()), int(out_of_range_mask.sum())


def inspect_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a structured quality report for the raw banking dataset."""
    dob_str = df["CustomerDOB"].astype("string").str.strip().fillna("")
    return {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "missing_pct": {col: round(float(pct), 2) for col, pct in (df.isna().mean() * 100).items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "sentinel_dob_1800": int(dob_str.isin({"1/1/1800", "01/01/1800"}).sum()),
        "amount_le_zero": int((df["TransactionAmount (INR)"] <= 0).sum()),
        "balance_le_zero": int((df["CustAccountBalance"] <= 0).sum()),
        "balance_lt_zero": int((df["CustAccountBalance"] < 0).sum()),
        "unique_customers_raw": int(df["CustomerID"].nunique(dropna=True)),
        "unique_locations": int(df["CustLocation"].nunique(dropna=True)),
        "gender_counts": {str(k): int(v) for k, v in df["CustGender"].value_counts(dropna=False).items()},
    }


def clean_transactions(
    df_raw: pd.DataFrame,
    source_file: str = "bank_transactions.csv",
    encoding_used: str = "utf-8",
) -> Tuple[pd.DataFrame, CleaningAudit]:
    """Clean raw banking transactions and return (clean_df, audit)."""
    df = df_raw.copy()
    raw_rows, raw_cols = df.shape
    steps = []

    # Step 1: Exact duplicates
    dup_mask = df.duplicated(keep="first")
    exact_dups = int(dup_mask.sum())
    if exact_dups > 0:
        df = df.loc[~dup_mask].copy()
    steps.append(
        {
            "step": "Check & remove exact duplicate rows",
            "removed": exact_dups,
            "remaining": len(df),
            "reason": "Exact duplicates inflate customer spend, balance, and transaction counts.",
        }
    )

    # Standardize column names and convert INR -> USD using documented 2016 exchange rate
    df = df.rename(columns={"TransactionAmount (INR)": "TransactionAmount"})
    df["TransactionAmount"] = (df["TransactionAmount"].astype(float) / INR_PER_USD).round(2)
    df["CustAccountBalance"] = (df["CustAccountBalance"].astype(float) / INR_PER_USD).round(2)
    df["TransactionID"] = df["TransactionID"].astype(str).str.strip()
    df["CustomerID"] = df["CustomerID"].astype(str).str.strip()

    # Step 2: Parse TransactionDate (DD/MM/YY)
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"], dayfirst=True, format="%d/%m/%y", errors="coerce"
    )
    bad_date_mask = df["TransactionDate"].isna()
    bad_date_rows = int(bad_date_mask.sum())
    if bad_date_rows > 0:
        df = df.loc[~bad_date_mask].copy()
        steps.append(
            {
                "step": "Drop rows with unparseable TransactionDate",
                "removed": bad_date_rows,
                "remaining": len(df),
                "reason": "Valid transaction dates are required for Recency and trend analysis.",
            }
        )

    # Extract transaction hour from HHMMSS integer
    df["TransactionHour"] = (df["TransactionTime"].fillna(0).astype(int) // 10000).clip(0, 23)
    df["TransactionDateStr"] = df["TransactionDate"].dt.strftime("%Y-%m-%d")
    df["TransactionMonth"] = df["TransactionDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["TransactionDate"].dt.day_name()

    # Step 3: Drop missing Account Balance (core clustering feature)
    missing_bal_mask = df["CustAccountBalance"].isna()
    missing_bal_rows = int(missing_bal_mask.sum())
    df = df.loc[~missing_bal_mask].copy()
    steps.append(
        {
            "step": "Drop rows with missing CustAccountBalance",
            "removed": missing_bal_rows,
            "remaining": len(df),
            "reason": "Account balance is a core wealth feature (only 0.23% of rows missing; avoids distorting wealth clusters via imputation).",
        }
    )

    # Step 4: Drop negative balances if any
    neg_bal_mask = df["CustAccountBalance"] < 0
    neg_bal_rows = int(neg_bal_mask.sum())
    if neg_bal_rows > 0:
        df = df.loc[~neg_bal_mask].copy()
        steps.append(
            {
                "step": "Drop negative CustAccountBalance rows",
                "removed": neg_bal_rows,
                "remaining": len(df),
                "reason": "Negative balances cannot be log1p-transformed cleanly and represent overdraft anomalies.",
            }
        )

    # Step 5: Remove non-positive TransactionAmount
    bad_amt_mask = df["TransactionAmount"] <= 0
    bad_amt_rows = int(bad_amt_mask.sum())
    df = df.loc[~bad_amt_mask].copy()
    steps.append(
        {
            "step": "Remove non-positive TransactionAmount (<= 0 INR)",
            "removed": bad_amt_rows,
            "remaining": len(df),
            "reason": "Zero-amount entries represent fee waivers, balance inquiries, or reversals rather than real spend.",
        }
    )

    # Step 6: Handle Gender & Location missingness WITHOUT dropping valid transactions
    missing_gender = int(df["CustGender"].isna().sum())
    df["CustGender"] = (
        df["CustGender"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"T": "Other"})
    )
    missing_loc = int(df["CustLocation"].isna().sum())
    df["CustLocation"] = (
        df["CustLocation"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    )
    steps.append(
        {
            "step": "Impute missing CustGender & CustLocation labels",
            "removed": 0,
            "remaining": len(df),
            "reason": f"Preserved {missing_gender:,} gender and {missing_loc:,} location rows as 'Unknown'/'UNKNOWN' to avoid discarding valid banking activity.",
        }
    )

    # Step 7: Parse DOB cleanly (fix 1/1/1800 sentinel & century pivot relative to 2016)
    ref_year = int(df["TransactionDate"].dt.year.max())
    ages, sentinel_dob, missing_dob, bad_age = _parse_dob_and_age(df["CustomerDOB"], ref_year=ref_year)
    df["CustomerAge"] = ages
    steps.append(
        {
            "step": "Clean CustomerDOB (1/1/1800 sentinel & 2-digit year pivot)",
            "removed": 0,
            "remaining": len(df),
            "reason": (
                f"Flagged {sentinel_dob:,} sentinel '1/1/1800' records, {missing_dob:,} missing DOBs, and "
                f"{bad_age:,} out-of-range ages (<15 or >100) as NaN without dropping valid transactions."
            ),
        }
    )

    audit = CleaningAudit(
        source_file=source_file,
        encoding_used=encoding_used,
        raw_rows=raw_rows,
        raw_columns=raw_cols,
        exact_duplicates_removed=exact_dups,
        missing_balance_rows=missing_bal_rows,
        non_positive_amount_rows=bad_amt_rows,
        negative_balance_rows=neg_bal_rows,
        invalid_date_rows=bad_date_rows,
        sentinel_dob_rows=sentinel_dob,
        missing_dob_rows=missing_dob,
        out_of_range_age_rows=bad_age,
        missing_gender_filled=missing_gender,
        missing_location_filled=missing_loc,
        clean_rows=int(len(df)),
        clean_unique_customers=int(df["CustomerID"].nunique()),
        clean_unique_transactions=int(df["TransactionID"].nunique()),
        clean_unique_locations=int(df["CustLocation"].nunique()),
        date_min=df["TransactionDate"].min().strftime("%Y-%m-%d"),
        date_max=df["TransactionDate"].max().strftime("%Y-%m-%d"),
        total_clean_amount=round(float(df["TransactionAmount"].sum()), 2),
        retention_rate_pct=round(len(df) / raw_rows * 100, 2),
        steps=steps,
    )
    return df, audit
