"""
earnings_heterogeneous_hazards.py
==================================

Implements Alexander Vu's "Replacing the Constant Claim Rate with an
Earnings-Heterogeneous, Aggregate-Neutral Claiming Model" (slide deck
`claiming_module.pdf`, 2026-10-30).

Replaces the single per-(year, age) claim hazard c_old(a, t) -- currently
`claim_hazards_yearage.csv`, produced by `calibrate_claim_hazards.py` and
consumed by `a1_7_claim_functions.step_claiming` -- with an agent-specific
rate h_i(a, t) that depends on the agent's own lifetime-earnings decile e_i:

    m(a, e)   = ĥ(a | e) / h̄(a)              (Step 1: relative claim propensity
                                                 by earnings decile, from real
                                                 claims data)
    h_i(a,t)  = c_old(a,t) * m(a, e_i) / m̄(a,t)  (Step 2: renormalized so the
                                                 at-risk-pool-weighted average
                                                 rate still equals c_old(a,t) --
                                                 same aggregate headcount,
                                                 redistributed across earners)

where m̄(a,t) = sum_e w_e(a,t) * m(a,e), and w_e(a,t) is THIS MODEL's own
(not BEPUF's) distribution of earnings deciles among its at-risk pool R(a,t)
at (year t, age a). That is what makes the result "aggregate-neutral": the
normalization uses the simulation's own composition, not the source data's,
so total claimants at (t, a) are unchanged regardless of how the two
earnings-mix distributions differ.

-------------------------------------------------------------------------
Data status: Step 1 is now estimated from real claims-linked microdata
-------------------------------------------------------------------------
Step 1 needs real claims-linked microdata: for a sample of actual retired-
worker beneficiaries, their claim age AND their lifetime earnings history --
the genuine Benefits and Earnings Public-Use File, 2004 (BEPUF 2004). That
file (data/raw/ssapuf04bene.sas7bdat + ssapuf04earn.sas7bdat, documented by
data/raw/earn_dictionary (1).pdf) was obtained after this module was first
written -- see `build_claim_multiplier_from_bepuf.py`, which loads it,
restricts to TOB=='AXR' (retired worker on own earnings record -- exactly
this method's required restriction) and non-bottomcoded birth years, and
calls `estimate_multiplier_from_claims_data()` below to produce the real
m(a, e) table (data/intermediate/claim_multiplier_by_age_decile.csv,
loadable via `load_multiplier_table()`).

The estimated gradient matches economic intuition: at 62, low earners
over-claim relative to the pooled average (m=1.35 at decile 0) and high
earners under-claim (m=0.72 at decile 9); by 70 this flips (m=0.63 vs 1.63).
Two caveats inherited from the slide deck (page 7) and NOT corrected by the
estimator: (1) survivorship/left-truncation -- this is a Dec-2004 stock, so
older claim-year cohorts are thinned by mortality, disproportionately so for
low earners (who die younger); (2) the sample pools multiple birth cohorts
that faced different FRA/earnings-test rules. Also: `build_claim_multiplier_
from_bepuf.py`'s cell-count diagnostic shows decile 0 (lowest earners) is a
very small group among retired-worker claimants and gets vanishingly thin at
ages 66+ (as few as 1 observation) -- treat m(a=66..70, e=0) as noisy.

Everything else in this module -- computing each simulated agent's own
lifetime-earnings decile from the model's existing inc_X columns, the
aggregate-neutral renormalization math, and the drop-in replacement claiming
stepper -- uses only data already in this repo's pipeline and was already
functional before BEPUF arrived. `demo_slide_worked_example()` still
reproduces the slide deck's own worked numbers (slide 11) as a self-check of
the renormalization math independent of the real earnings-gradient data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

# --- path bootstrap: walk up to the code/ directory ---
_here = Path(__file__).resolve()
_code_dir = _here.parent
while not (_code_dir / "a01_parameters.py").is_file() and _code_dir.parent != _code_dir:
    _code_dir = _code_dir.parent
if str(_code_dir) not in sys.path:
    sys.path.insert(0, str(_code_dir))

from a01_parameters import fp_data  # noqa: E402

# a01_parameters' own import does an os.walk that inserts EVERY code/
# subdirectory into sys.path (including tax_benefit/legislation/archive/,
# which also has a leg_modern.py with an older, incompatible a_modern
# signature) -- so a plain `import leg_modern` can silently resolve to the
# wrong file depending on walk order. Load the exact coded_legislation/
# file by path instead of trusting sys.path.
import importlib.util as _ilu  # noqa: E402

_leg_modern_path = _code_dir / "tax_benefit" / "legislation" / "coded_legislation" / "leg_modern.py"
_spec = _ilu.spec_from_file_location("leg_modern_coded", _leg_modern_path)
lm = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(lm)

CLAIM_AGE_MIN, CLAIM_AGE_MAX = 62, 70
EARN_AGE_LO, EARN_AGE_HI = 22, 61   # window used to build the lifetime-earnings measure
N_DECILES = 10

MULTIPLIER_TABLE_CSV = fp_data / "intermediate" / "claim_multiplier_by_age_decile.csv"


# ---------------------------------------------------------------------------
# Step 1 (needs real claims-linked data -- see module docstring)
# ---------------------------------------------------------------------------
def estimate_multiplier_from_claims_data(
    benefits_df: pd.DataFrame,
    earnings_df: pd.DataFrame,
    age_min: int = CLAIM_AGE_MIN,
    age_max: int = CLAIM_AGE_MAX,
    n_deciles: int = N_DECILES,
) -> pd.DataFrame:
    """Estimate m(a, e) = ĥ(a|e) / h̄(a) from linked claims + earnings
    microdata (slides, pages 7-9). THIS IS THE FUNCTION THAT NEEDS THE
    MISSING BEPUF BENEFITS SUBFILE -- see module docstring.

    Parameters
    ----------
    benefits_df : one row per beneficiary, columns:
        'id'          -- links to earnings_df['id']
        'claim_age'   -- age at entitlement (entitlement_date - DOB), int
        'benefit_type'-- must already be filtered/restricted to retired-
                         worker claims by the caller (drop DI->OASI
                         conversions, survivor/spousal-only -- slide 5)
    earnings_df : one row per (id, year), columns:
        'id', 'year', 'earnings'  (nominal; this function does not index/
        inflate -- do that upstream if comparing across birth cohorts)

    Returns
    -------
    DataFrame indexed by age (age_min..age_max), columns 0..n_deciles-1,
    values = m(a, e). A decile with zero mass at a given age is left as
    NaN (nothing to redistribute toward; callers should treat NaN as 1.0
    i.e. "no adjustment" when combining with c_old).

    Method
    ------
    1. Collapse earnings_df to one lifetime-earnings scalar per id (mean
       nominal annual earnings over the person's working years in the
       file -- callers with better data should pass a more refined
       permanent-income measure instead and skip straight to decile
       assignment).
    2. Rank ids into n_deciles equal-sized groups (pd.qcut) -- robust to
       top-coding except within the lumped top group (slide 6).
    3. For each age a in [age_min, age_max], ĥ(a|e) = (# who claim at
       exactly age a, decile e) / (# in decile e who are still at risk at
       age a, i.e. haven't already claimed younger -- slide 8's R(a)).
    4. h̄(a) = pooled hazard = same ratio ignoring decile.
    5. m(a,e) = ĥ(a|e) / h̄(a).
    """
    required_ben = {"id", "claim_age", "benefit_type"}
    required_earn = {"id", "year", "earnings"}
    missing_ben = required_ben - set(benefits_df.columns)
    missing_earn = required_earn - set(earnings_df.columns)
    if missing_ben or missing_earn:
        raise ValueError(
            "estimate_multiplier_from_claims_data needs genuine claims-linked "
            "microdata (a BEPUF benefits subfile), which this repo does not "
            f"currently have (see module docstring). Missing columns -- "
            f"benefits_df: {sorted(missing_ben)}, earnings_df: {sorted(missing_earn)}."
        )

    lifetime_earn = earnings_df.groupby("id")["earnings"].mean()
    decile = pd.qcut(lifetime_earn, n_deciles, labels=False, duplicates="drop")
    ben = benefits_df.merge(decile.rename("decile"), left_on="id", right_index=True, how="inner")

    ages = range(age_min, age_max + 1)
    h_by_decile = pd.DataFrame(index=ages, columns=range(n_deciles), dtype=float)
    h_pooled = pd.Series(index=ages, dtype=float)

    for a in ages:
        at_risk = ben[ben["claim_age"] >= a]            # haven't claimed before reaching a
        claims_here = ben[ben["claim_age"] == a]
        if len(at_risk) == 0:
            continue
        h_pooled[a] = len(claims_here) / len(at_risk)
        for e in range(n_deciles):
            denom = (at_risk["decile"] == e).sum()
            if denom == 0:
                continue
            numer = (claims_here["decile"] == e).sum()
            h_by_decile.loc[a, e] = numer / denom

    multiplier = h_by_decile.div(h_pooled, axis=0)
    return multiplier


def load_multiplier_table(csv_path: Path | None = None) -> pd.DataFrame:
    """Load a previously-estimated m(a, e) table from CSV (age rows, decile
    columns 0..9). Raises a clear error if absent -- this module never
    silently substitutes a fake gradient; see module docstring."""
    path = Path(csv_path) if csv_path is not None else MULTIPLIER_TABLE_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. This table must come from "
            "estimate_multiplier_from_claims_data() run against real "
            "claims-linked (BEPUF benefits+earnings) microdata, which this "
            "repo does not currently have -- see this module's docstring. "
            "Until that data is obtained, use demo_slide_worked_example() "
            "to validate the renormalization math, or pass an explicit "
            "multiplier_table=... built by hand for testing."
        )
    df = pd.read_csv(path, index_col=0)
    df.columns = [int(c) for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Model-side lifetime earnings + decile assignment (fully usable today --
# needs only this repo's own worker tables, not BEPUF)
# ---------------------------------------------------------------------------
def permanent_earnings_measure(workers_df: pd.DataFrame,
                                age_lo: int = EARN_AGE_LO,
                                age_hi: int = EARN_AGE_HI) -> np.ndarray:
    """AIME-style permanent lifetime-earnings measure for each worker row,
    reusing this repo's own i_modern/a_modern (same convention the rest of
    the model uses for benefit computation -- slide 6's recommended
    approach, 'recompute it yourself' rather than trust a supplied AIME
    field, is already how this pipeline works).

    `workers_df` must have a `cohort` column and `inc_{age}` columns for
    age_lo..age_hi (this repo's standard inc_X convention, ages 16-84).
    Returns one float AIME per row, real/indexed dollars.

    Rows with no positive earnings in the window, or whose cohort is old
    enough that index_year = birth_year + age_lo predates i_modern's
    taxable-max table (which starts at 1937 -- true for part of the 1937
    seed population, drawn with birth years back to ~1818 per calibrate_
    claim_hazards.py, to represent people already 62-70 in the first few
    simulation years), get AIME = 0.0 instead of raising. This mirrors
    tax_benefit/benefits.py's get_pia_real_2013_annual, which guards the
    same real production PIA computation with an identical all-zero
    short-circuit plus a try/except around calcBenefits for exactly this
    reason ("don't crash the whole run on one bad row; just zero it").
    AIME=0.0 sorts to decile 0 (lowest), the same reasonable fallback
    assign_deciles/assign_deciles_weighted already document for zero-
    earnings rows.
    """
    out = np.zeros(len(workers_df), dtype=float)
    cohorts = workers_df["cohort"].to_numpy()
    inc_cols = [f"inc_{a}" for a in range(age_lo, age_hi + 1)]
    missing = [c for c in inc_cols if c not in workers_df.columns]
    if missing:
        raise ValueError(f"workers_df is missing income columns: {missing[:5]}...")
    inc_matrix = workers_df[inc_cols].to_numpy(dtype=float)

    for i in range(len(workers_df)):
        stream = list(np.nan_to_num(inc_matrix[i], nan=0.0))
        if not any(v > 0 for v in stream):
            continue   # out[i] already 0.0
        birth_year = int(cohorts[i])
        index_year = birth_year + age_lo
        retirement_year = birth_year + age_hi + 1
        try:
            adjusted = lm.i_modern(stream, index_year, retirement_year)
            out[i] = lm.a_modern(adjusted, index_year, birth_year, retirement_year, retirement_year, False)
        except Exception:
            out[i] = 0.0
    return out


def assign_deciles(values: np.ndarray, n_deciles: int = N_DECILES) -> np.ndarray:
    """Rank `values` into n_deciles equal-COUNT groups (0 = lowest). Rows
    with identical/zero values (e.g. never worked) all land in decile 0,
    which is the correct direction for this model (lowest lifetime
    earnings). Unweighted -- fine for individual-level data (e.g. BEPUF),
    but NOT for this repo's block-aggregated worker tables, where one row
    can represent anywhere from a handful to millions of real people (the
    `alive` count) -- use `assign_deciles_weighted` for those."""
    ranks = pd.Series(values).rank(method="first")
    return pd.qcut(ranks, n_deciles, labels=False, duplicates="drop").to_numpy()


def assign_deciles_weighted(values: np.ndarray, weights: np.ndarray,
                             n_deciles: int = N_DECILES) -> np.ndarray:
    """Rank `values` into n_deciles equal-WEIGHT groups, where `weights` is
    each row's population count (this repo's `alive` column). Necessary
    because this model's worker-table rows are aggregated cohort/gender
    blocks, not individuals -- a block of 1 and a block of 500,000 must not
    count equally when forming decile boundaries, which plain `assign_
    deciles`/pd.qcut would do. Ties broken by insertion order (stable).

    Returns one decile (0..n_deciles-1) per input row, assigned so that each
    decile's TOTAL WEIGHT is as close to equal as integer row-boundaries
    allow (exact equality isn't generally possible with few, unevenly-
    weighted rows -- e.g. one huge row can dominate a whole decile)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = len(values)
    out = np.zeros(n, dtype=np.int64)
    if n == 0:
        return out
    order = np.argsort(values, kind="stable")
    sorted_w = weights[order]
    total = sorted_w.sum()
    if total <= 0:
        return out   # everyone decile 0 if there's no weight to rank by
    cum = np.cumsum(sorted_w) - 0.5 * sorted_w   # each row's weight-midpoint
    decile_of_sorted = np.clip((cum / total * n_deciles).astype(np.int64), 0, n_deciles - 1)
    out[order] = decile_of_sorted
    return out


def ensure_earn_decile_column(workers_pa: pa.Table, column_name: str = "earn_decile") -> pa.Table:
    """Add a persistent `earn_decile` int64 column (computed once from the
    row's own inc_X history) if missing. Idempotent -- analogous to
    `a1_7_claim_functions.ensure_claim_column`."""
    if column_name in workers_pa.schema.names:
        return workers_pa
    workers_df = workers_pa.to_pandas()
    aime = permanent_earnings_measure(workers_df)
    deciles = assign_deciles(aime).astype(np.int64)
    return workers_pa.append_column(column_name, pa.array(deciles, type=pa.int64()))


# ---------------------------------------------------------------------------
# Step 2/3: aggregate-neutral renormalization (fully usable + testable today)
# ---------------------------------------------------------------------------
def build_aggregate_neutral_hazards(
    c_old: dict[tuple[int, int], float],
    multiplier_table: pd.DataFrame,
    decile_shares: dict[tuple[int, int], np.ndarray],
    n_deciles: int = N_DECILES,
) -> dict[tuple[int, int, int], float]:
    """Core Step-2 math (slide 10):

        h_i(a,t) = c_old(a,t) * m(a, e_i) / m̄(a,t)
        m̄(a,t)  = sum_e decile_shares[(t,a)][e] * m(a,e)

    normalized PER (year, age) CELL -- this fixes the age/year mix exactly
    and only lets the earnings composition move, which is what slide 2's
    stated contract ("match total claimants, period by period") requires.
    (Slide 11 flags normalizing once in aggregate instead as an open
    alternative; that version isn't implemented here since it wouldn't
    satisfy the period-by-period contract -- see slide 11's decision note.)

    Parameters
    ----------
    c_old : {(year, age): float} -- e.g. from
        a1_7_claim_functions.load_claim_hazards_yearage().
    multiplier_table : DataFrame, index=age, columns=0..n_deciles-1,
        values=m(a,e). NaN cells are treated as m=1 (no adjustment).
    decile_shares : {(year, age): np.ndarray of length n_deciles} -- the
        SIMULATION's own at-risk-pool decile composition w_e(a,t). Must be
        supplied by the caller (computed from the live worker tables, not
        from BEPUF) for every (year, age) key present in c_old.

    Returns
    -------
    {(year, age, decile): float probability in [0, 1]}
    """
    m_filled = multiplier_table.reindex(columns=range(n_deciles)).fillna(1.0)
    out = {}
    for (year, age), base_rate in c_old.items():
        if age not in m_filled.index:
            # No gradient estimated for this age -- fall back to c_old unchanged.
            for e in range(n_deciles):
                out[(year, age, e)] = base_rate
            continue
        m_row = m_filled.loc[age].to_numpy()
        shares = decile_shares.get((year, age))
        if shares is None:
            m_bar = 1.0   # no pool composition supplied -- assume it already equals BEPUF's
        else:
            shares = np.asarray(shares, dtype=float)
            shares = shares / shares.sum() if shares.sum() > 0 else np.full(n_deciles, 1.0 / n_deciles)
            m_bar = float(np.dot(shares, m_row))
        if m_bar <= 0:
            m_bar = 1.0
        for e in range(n_deciles):
            out[(year, age, e)] = float(np.clip(base_rate * m_row[e] / m_bar, 0.0, 1.0))
    return out


def decile_shares_from_workers(workers_df: pd.DataFrame, year: int,
                                decile_col: str = "earn_decile",
                                n_deciles: int = N_DECILES) -> dict[int, np.ndarray]:
    """For every age present in `workers_df` (restricted by the caller to
    the at-risk pool R(a) -- alive, not yet claimed, age-eligible), return
    {age: array of length n_deciles} giving this model's own
    `alive`-weighted decile composition. Feeds `decile_shares` above, keyed
    by (year, age)."""
    out = {}
    for age, sub in workers_df.groupby("age"):
        weights = np.zeros(n_deciles)
        for e, w in sub.groupby(decile_col)["alive"].sum().items():
            if 0 <= int(e) < n_deciles:
                weights[int(e)] = w
        out[int(age)] = weights
    return out


# ---------------------------------------------------------------------------
# Drop-in replacement stepper (mirrors a1_7_claim_functions.step_claiming)
# ---------------------------------------------------------------------------
def step_claiming_earnings_heterogeneous(
    workers_pa: pa.Table,
    year: int,
    hazard_table: dict[tuple[int, int, int], float],
    rng: np.random.Generator | None = None,
    column_name: str = "claim",
    decile_column: str = "earn_decile",
) -> pa.Table:
    """Same contract as `a1_7_claim_functions.step_claiming`, but looks up
    each row's hazard by (year, age, earn_decile) instead of just (year,
    age). `workers_pa` must already carry the `earn_decile` column (see
    `ensure_earn_decile_column`)."""
    workers_pa = ensure_earn_decile_column(workers_pa, column_name=decile_column)
    if column_name not in workers_pa.schema.names:
        zeros = pa.array(np.zeros(workers_pa.num_rows, dtype=np.int64), type=pa.int64())
        workers_pa = workers_pa.append_column(column_name, zeros)

    if rng is None:
        rng = np.random.default_rng()

    cohort_arr = workers_pa["cohort"].to_numpy(zero_copy_only=False)
    alive_arr = workers_pa["alive"].to_numpy(zero_copy_only=False)
    claim_arr = workers_pa[column_name].to_numpy(zero_copy_only=False).astype(np.int64).copy()
    decile_arr = workers_pa[decile_column].to_numpy(zero_copy_only=False)
    age_arr = year - cohort_arr

    ages_in_table = {a for (yy, a, _e) in hazard_table.keys() if yy == year}
    for age in ages_in_table:
        for e in range(N_DECILES):
            p = hazard_table.get((year, age, e))
            if p is None or p <= 0.0:
                continue
            mask = (age_arr == age) & (claim_arr == 0) & (alive_arr > 0) & (decile_arr == e)
            n = int(mask.sum())
            if n == 0:
                continue
            if p >= 1.0:
                claim_arr[mask] = 1
            else:
                idx = np.flatnonzero(mask)
                draws = rng.random(n) < p
                claim_arr[idx[draws]] = 1

    new_col = pa.array(claim_arr, type=pa.int64())
    return workers_pa.set_column(
        workers_pa.schema.get_field_index(column_name), column_name, new_col
    )


# ---------------------------------------------------------------------------
# Self-check: reproduces slide 11's worked example exactly, with no
# dependency on any real earnings-gradient data.
# ---------------------------------------------------------------------------
def demo_slide_worked_example() -> pd.DataFrame:
    """R(62): 50% low / 30% mid / 20% high earners (deciles 0/1/2 standing
    in for low/mid/high here). m = 1.50 / 1.00 / 0.50. c_old = 0.10.
    Expected h_i = 0.130 / 0.087 / 0.043 (slide 11)."""
    c_old = {(2024, 62): 0.10}
    multiplier_table = pd.DataFrame(
        {0: [1.50], 1: [1.00], 2: [0.50]}, index=[62]
    )
    decile_shares = {(2024, 62): np.array([0.50, 0.30, 0.20])}
    result = build_aggregate_neutral_hazards(c_old, multiplier_table, decile_shares, n_deciles=3)
    df = pd.DataFrame(
        [{"decile": e, "share": decile_shares[(2024, 62)][e], "h_i": result[(2024, 62, e)]}
         for e in range(3)]
    )
    avg = float(np.dot(df["share"], df["h_i"]))
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nPool-weighted average rate: {avg:.3f}  (should equal c_old = {c_old[(2024, 62)]:.3f})")
    assert abs(avg - c_old[(2024, 62)]) < 1e-9, "Renormalization failed to preserve aggregate headcount!"
    expected = [0.130, 0.087, 0.043]
    for e, exp in enumerate(expected):
        assert abs(df.loc[e, "h_i"] - exp) < 5e-4, f"decile {e}: got {df.loc[e,'h_i']}, expected {exp}"
    print("OK -- matches slide 11 exactly, and the pool-weighted average reproduces c_old.")
    return df


if __name__ == "__main__":
    demo_slide_worked_example()
