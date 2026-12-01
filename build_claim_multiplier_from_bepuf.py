"""
build_claim_multiplier_from_bepuf.py
=====================================

Driver script: loads the real Benefits and Earnings Public-Use File, 2004
(BEPUF 2004) -- data/raw/ssapuf04bene.sas7bdat + ssapuf04earn.sas7bdat,
documented by data/raw/earn_dictionary (1).pdf -- and runs Step 1 of the
earnings-heterogeneous claiming model (see earnings_heterogeneous_hazards.py)
for real: estimates m(a, e) = h-hat(a|e) / h-bar(a), the claim-age-by-
earnings-decile multiplier table, and writes it to
data/intermediate/claim_multiplier_by_age_decile.csv.

This is the piece that was missing when earnings_heterogeneous_hazards.py
was first written (only earnings-only extracts existed then). With the
genuine linked benefits+earnings microdata now available, this script
replaces that placeholder gap.

Filtering, per the official data dictionary:
  - TOB == 'AXR' ("Retired worker -- entitled to benefits as a retired
    worker on his or her own earnings history") -- this is exactly the
    slide deck's required restriction ("retired-worker claims only, drop
    DI->OASI conversions, survivor/spousal-only").
  - YOB != 1910 dropped -- 1910 is BEPUF's bottomcode placeholder for any
    real birth year before 1914 (the dictionary: "each year of birth
    before 1914 is replaced with 1910, the national mean of YOB values
    before 1914"). claim_age = YOCE - YOB would be unreliable for these
    rows since YOB is a group average, not their real birth year.
  - claim_age restricted to [62, 70] (the slide deck's target age range,
    a in {62,...,70}) when estimating the table.

Known limitations of this estimate (slide deck page 7, "Method -- flags to
point out", both still apply here and are NOT corrected by this script):
  1. Survivorship / left-truncation: this is a Dec-2004 STOCK, so someone
     who claimed at 62 in 1985 had to survive ~20 years to appear in this
     sample; someone who claimed at 62 in 2003 only had to survive ~1 year.
     Earlier claim-age cohorts are differentially thinned by mortality, and
     low earners (who die younger) are disproportionately selected out of
     the early-claiming cells for older cohorts.
  2. Cross-cohort/cross-regime pooling: claimants here span birth cohorts
     that faced different FRA rules and the 2000 earnings-test elimination,
     so this single cross-sectional gradient blends behavior from several
     different policy regimes.
Neither issue is fixed here; this script reproduces the method exactly as
specified, with these caveats inherited as-is.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve()
sys.path.insert(0, str(_here.parent))
import earnings_heterogeneous_hazards as ehh  # noqa: E402

BENE_PATH = Path("/Users/richardclark/Downloads/data/raw/ssapuf04bene.sas7bdat")
EARN_PATH = Path("/Users/richardclark/Downloads/data/raw/ssapuf04earn.sas7bdat")

BOTTOMCODE_YOB = 1910   # BEPUF's placeholder for "born before 1914"
RETIRED_WORKER_TOB = "AXR"


def load_benefits_df() -> pd.DataFrame:
    bene = pd.read_sas(BENE_PATH, format="sas7bdat", encoding="latin1")
    bene = bene[(bene["TOB"] == RETIRED_WORKER_TOB) & (bene["YOB"] != BOTTOMCODE_YOB)].copy()
    bene["id"] = bene["ID"].astype(int)
    bene["claim_age"] = (bene["YOCE"] - bene["YOB"]).astype(int)
    bene["benefit_type"] = bene["TOB"]
    return bene[["id", "claim_age", "benefit_type"]]


def load_earnings_df() -> pd.DataFrame:
    earn = pd.read_sas(EARN_PATH, format="sas7bdat", encoding="latin1")
    year_cols = [c for c in earn.columns if c.startswith("SSTE")]
    earn["id"] = earn["ID"].astype(int)
    long = earn.melt(id_vars="id", value_vars=year_cols, var_name="year_col", value_name="earnings")
    long["year"] = long["year_col"].str.replace("SSTE", "", regex=False).astype(int)
    return long[["id", "year", "earnings"]]


def cell_counts(benefits_df: pd.DataFrame, earnings_df: pd.DataFrame,
                 age_min: int = ehh.CLAIM_AGE_MIN, age_max: int = ehh.CLAIM_AGE_MAX,
                 n_deciles: int = ehh.N_DECILES) -> pd.DataFrame:
    """Sample size per (age, decile) cell -- so thin cells (mostly late claim
    ages, which are rare in the data) can be flagged rather than trusted
    blindly."""
    lifetime_earn = earnings_df.groupby("id")["earnings"].mean()
    decile = pd.qcut(lifetime_earn, n_deciles, labels=False, duplicates="drop")
    ben = benefits_df.merge(decile.rename("decile"), left_on="id", right_index=True, how="inner")
    ages = range(age_min, age_max + 1)
    counts = pd.DataFrame(index=ages, columns=range(n_deciles), dtype=int)
    for a in ages:
        claims_here = ben[ben["claim_age"] == a]
        for e in range(n_deciles):
            counts.loc[a, e] = int((claims_here["decile"] == e).sum())
    return counts


def main():
    print("Loading BEPUF 2004 benefits + earnings subfiles...")
    benefits_df = load_benefits_df()
    earnings_df = load_earnings_df()
    print(f"  retired-worker claims (TOB=AXR, YOB bottomcode excluded): {len(benefits_df):,}")
    print(f"  earnings records (person-years): {len(earnings_df):,}")

    counts = cell_counts(benefits_df, earnings_df)
    print("\nSample size per (claim_age, earnings decile) cell:")
    print(counts.to_string())
    thin = (counts < 30).sum().sum()
    if thin:
        print(f"\n  NOTE: {thin} of {counts.size} cells have fewer than 30 observations "
              "(mostly late claim ages, which are rare) -- treat those m(a,e) "
              "values as noisy.")

    multiplier = ehh.estimate_multiplier_from_claims_data(benefits_df, earnings_df)
    print("\nEstimated m(a, e) = h-hat(a|e) / h-bar(a):")
    print(multiplier.round(3).to_string())

    ehh.MULTIPLIER_TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    multiplier.to_csv(ehh.MULTIPLIER_TABLE_CSV)
    print(f"\nWrote {ehh.MULTIPLIER_TABLE_CSV}")


if __name__ == "__main__":
    main()
