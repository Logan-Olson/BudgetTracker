#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Translations (same as the R case_match() blocks)
# ----------------------------------------------------------------------------
TYPE_MAP = {"PRIJEM": "credit", "VYDAJ": "withdrawal", "VYBER": "withdrawal"}
OPERATION_MAP = {
    "VKLAD": "cash deposit",
    "VYBER": "cash withdrawal",
    "VYBER KARTOU": "card withdrawal",
    "PREVOD Z UCTU": "collection from another bank",
    "PREVOD NA UCET": "remittance to another bank",
}
K_SYMBOL_MAP = {
    "POJISTNE": "insurance payment",
    "SLUZBY": "statement fee",
    "UROK": "interest credited",
    "SANKC": "sanction interest",
    "SIPO": "household payment",
    "DUCHOD": "pension",
    "UVER": "loan payment",
}
FREQUENCY_MAP = {
    "POPLATEK MESICNE": "monthly issuance",
    "POPLATEK TYDNE": "weekly issuance",
    "POPLATEK PO OBRATU": "issuance after transaction",
}
# monthly flow column -> translated k_symbol it sums
FLOWS = {
    "pension_in": "pension",
    "household_out": "household payment",
    "loanpay_out": "loan payment",
    "insurance_out": "insurance payment",
    "interest_in": "interest credited",
}
LAGGED_FLOWS = {
    "pension_lag1": "pension_in",
    "household_lag1": "household_out",
    "loanpay_lag1": "loanpay_out",
    "insurance_lag1": "insurance_out",
    "interest_lag1": "interest_in",
}
OUT_COLS = [
    "account_id", "month", "end_balance", "bal_lag1", "bal_lag2", "credits_lag1",
    "debits_lag1", "credits_avg3", "debits_avg3", "bal_mean_prior", "ntrans_lag1",
    "loan_payment", "has_card", "gender", "frequency", "pension_lag1",
    "household_lag1", "loanpay_lag1", "insurance_lag1", "interest_lag1",
]


# ----------------------------------------------------------------------------
# Reading helpers
# ----------------------------------------------------------------------------
def norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def require(df: pd.DataFrame, table: str, cols) -> pd.DataFrame:
    """Check columns exist; tolerate small naming differences like birthnumber."""
    squashed = {c.replace("_", ""): c for c in df.columns}
    for want in cols:
        if want in df.columns:
            continue
        hit = squashed.get(want.replace("_", ""))
        if hit is None:
            sys.exit(f"{table}: missing column '{want}'. Columns found: {list(df.columns)}")
        df = df.rename(columns={hit: want})
    return df


def read_small(folder: Path, name: str) -> pd.DataFrame:
    for ext in (".xlsx", ".xls", ".csv", ".asc"):
        path = folder / f"{name}{ext}"
        if path.exists():
            if ext in (".xlsx", ".xls"):
                return norm_cols(pd.read_excel(path))
            return norm_cols(pd.read_csv(path, sep=None, engine="python"))
    sys.exit(f"Could not find {name}.xlsx (or .csv/.asc) in {folder}")


def parse_date(s: pd.Series) -> pd.Series:
    """YYMMDD numbers or text (optionally followed by ' 00:00:00'), ISO text, or real dates."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    txt = (s.astype("string").str.strip()
             .str.split(r"\s+", n=1, regex=True).str[0]
             .str.replace(r"\.0+$", "", regex=True))
    out = pd.to_datetime(txt.str.zfill(6), format="%y%m%d", errors="coerce")
    iso = txt.where(txt.str.contains("-", na=False))
    if iso.notna().any():
        out = out.fillna(pd.to_datetime(iso, errors="coerce"))
    return out


def to_number(s: pd.Series) -> pd.Series:
    """Numbers that may use a decimal point or a decimal comma."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype("string").str.strip().str.replace(",", ".", regex=False),
                         errors="coerce")


def month_start(s: pd.Series) -> pd.Series:
    return s.dt.to_period("M").dt.to_timestamp()


# ----------------------------------------------------------------------------
# 1. Transactions
# ----------------------------------------------------------------------------
def load_trans(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", dtype=str, low_memory=False)
    if df.shape[1] == 1: 
        df = pd.read_csv(path, sep=",", dtype=str, low_memory=False)
    df = require(norm_cols(df), "trans",
                 ["trans_id", "account_id", "date", "type", "amount", "balance", "k_symbol"])
    if "operation" not in df.columns:
        df["operation"] = np.nan

    for c in ["type", "operation", "k_symbol"]: 
        s = df[c].str.strip()
        df[c] = s.where(s != "")

    df["trans_id"] = to_number(df["trans_id"])
    df["account_id"] = to_number(df["account_id"])
    df["amount"] = to_number(df["amount"])
    df["balance"] = to_number(df["balance"])
    df["date"] = parse_date(df["date"])
    df["type"] = df["type"].replace(TYPE_MAP)
    df["operation"] = df["operation"].replace(OPERATION_MAP)
    df["k_symbol"] = df["k_symbol"].replace(K_SYMBOL_MAP).fillna("none")

    bad = df["date"].isna() | df["account_id"].isna()
    if bad.mean() > 0.5:
        sys.exit("Most trans dates could not be parsed; check the date column format.")
    if bad.any():
        print(f"  Dropping {bad.sum():,} trans rows with an unreadable date or account_id")
        df = df[~bad]
    df["account_id"] = df["account_id"].astype(int)
    return df


# ----------------------------------------------------------------------------
# 2. One row per account per month
# ----------------------------------------------------------------------------
def monthly_summary(trans: pd.DataFrame) -> pd.DataFrame:
    t = trans.sort_values(["account_id", "date", "trans_id"], kind="mergesort").copy()
    t["month"] = month_start(t["date"])

    is_credit = t["type"].eq("credit")
    is_debit = t["type"].notna() & ~is_credit  # everything that is not a credit
    t["total_credits"] = t["amount"].where(is_credit, 0.0)
    t["total_debits"] = t["amount"].where(is_debit, 0.0)
    for col, symbol in FLOWS.items():
        t[col] = t["amount"].where(t["k_symbol"].eq(symbol), 0.0)

    keys = ["account_id", "month"]
    agg = t.groupby(keys, sort=True).agg(
        n_transactions=("trans_id", "size"),
        total_credits=("total_credits", "sum"),
        total_debits=("total_debits", "sum"),
        **{c: (c, "sum") for c in FLOWS},
    )
    
    end_balance = (t.drop_duplicates(keys, keep="last")
                    .set_index(keys)["balance"].rename("end_balance"))
    return agg.join(end_balance).reset_index()


# ----------------------------------------------------------------------------
# 3. Fill empty months, 4. add lags
# ----------------------------------------------------------------------------
def complete_panel(monthly: pd.DataFrame) -> pd.DataFrame:
    spans = monthly.groupby("account_id")["month"].agg(["min", "max"])
    grid = pd.concat(
        [pd.DataFrame({"account_id": acc, "month": pd.date_range(lo, hi, freq="MS")})
         for acc, lo, hi in zip(spans.index, spans["min"], spans["max"])],
        ignore_index=True)
    panel = grid.merge(monthly, on=["account_id", "month"], how="left")
    zero_cols = ["n_transactions", "total_credits", "total_debits", *FLOWS]
    panel[zero_cols] = panel[zero_cols].fillna(0)
    panel["end_balance"] = panel.groupby("account_id")["end_balance"].ffill()
    return panel.sort_values(["account_id", "month"]).reset_index(drop=True)


def add_lags(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby("account_id")
    p["bal_lag1"] = g["end_balance"].shift(1)
    p["bal_lag2"] = g["end_balance"].shift(2)
    p["credits_lag1"] = g["total_credits"].shift(1)
    p["debits_lag1"] = g["total_debits"].shift(1)
    p["ntrans_lag1"] = g["n_transactions"].shift(1)
    p["credits_avg3"] = sum(g["total_credits"].shift(k) for k in (1, 2, 3)) / 3
    p["debits_avg3"] = sum(g["total_debits"].shift(k) for k in (1, 2, 3)) / 3
    
    running_mean = g["end_balance"].cumsum() / (g.cumcount() + 1)
    p["bal_mean_prior"] = running_mean.groupby(p["account_id"]).shift(1)
    for new, src in LAGGED_FLOWS.items():
        p[new] = g[src].shift(1)
    return p


# ----------------------------------------------------------------------------
# 5. Account-level facts (OWNER rows only)
# ----------------------------------------------------------------------------
def build_static(folder: Path) -> pd.DataFrame:
    disp = require(read_small(folder, "disp"), "disp", ["disp_id", "client_id", "account_id", "type"])
    client = read_small(folder, "client")
    account = require(read_small(folder, "account"), "account", ["account_id", "frequency"])
    card = require(read_small(folder, "card"), "card", ["disp_id", "issued"])
    loan = require(read_small(folder, "loan"), "loan", ["account_id", "date", "payments"])
    client = require(client, "client", ["client_id"])

    owners = disp[disp["type"].astype(str).str.strip().str.upper().eq("OWNER")]
    owners = owners[["disp_id", "client_id", "account_id"]]

    # gender: women have 50 added to the month in birth_number (YYMMDD)
    if "birth_number" in client.columns or any(c.replace("_", "") == "birthnumber" for c in client.columns):
        client = require(client, "client", ["birth_number"])
        month = (pd.to_numeric(client["birth_number"], errors="coerce") // 100) % 100
        client["gender"] = np.where(month.isna(), None, np.where(month > 12, "F", "M"))
    elif "gender" not in client.columns:
        sys.exit("client: needs birth_number (or a gender column).")
    owners = owners.merge(client[["client_id", "gender"]], on="client_id", how="left")

    account = account[["account_id", "frequency"]].copy()
    account["frequency"] = account["frequency"].astype(str).str.strip().replace(FREQUENCY_MAP)
    owners = owners.merge(account, on="account_id", how="left")

    # Cards are matched through the OWNER's disposition only, as in the R version.
    card = card[["disp_id", "issued"]].copy()
    card["card_issued"] = parse_date(card["issued"])
    owners = owners.merge(card[["disp_id", "card_issued"]], on="disp_id", how="left")

    loan = loan[["account_id", "date", "payments"]].copy()
    loan["loan_date"] = parse_date(loan["date"])
    loan["payments"] = to_number(loan["payments"])
    owners = owners.merge(loan[["account_id", "loan_date", "payments"]], on="account_id", how="left")

    dup = owners["account_id"].duplicated()
    if dup.any():
        sys.exit(f"{dup.sum()} accounts appear more than once after joining (a card, loan or owner "
                 f"key is not unique). Example account_id: {owners.loc[dup, 'account_id'].iloc[0]}")
    return owners.drop(columns=["disp_id", "client_id"])


# ----------------------------------------------------------------------------
# 6. Assemble
# ----------------------------------------------------------------------------
def build_model_df(folder: Path, trans_path: Path) -> pd.DataFrame:
    print("Reading transactions...")
    trans = load_trans(trans_path)
    print(f"  {len(trans):,} transactions, {trans['account_id'].nunique():,} accounts")

    print("Summarising by account and month...")
    panel = add_lags(complete_panel(monthly_summary(trans)))

    print("Attaching account facts...")
    m = panel.merge(build_static(folder), on="account_id", how="left")

    loan_from = month_start(m["loan_date"])
    has_loan = loan_from.notna() & (m["month"] >= loan_from)
    
    m["loan_payment"] = np.where(has_loan, m["payments"], 0.0)
    card_from = month_start(m["card_issued"])
    m["has_card"] = (card_from.notna() & (m["month"] >= card_from)).astype(int)

    m = m.dropna(subset=["bal_lag2", "credits_avg3"])
    m = m[OUT_COLS].copy()
    m["month"] = m["month"].dt.strftime("%Y-%m-%d")
    return m.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Tie-out against the R export
# ----------------------------------------------------------------------------
def compare(py: pd.DataFrame, r_path: Path, tol: float = 1e-6) -> None:
    r = pd.read_csv(r_path)
    missing = [c for c in OUT_COLS if c not in r.columns]
    if missing:
        print(f"R file is missing columns {missing}; cannot compare.")
        return
    key = ["account_id", "month"]
    j = py.merge(r[OUT_COLS], on=key, how="outer", suffixes=("_py", "_r"), indicator=True)
    both = j[j["_merge"] == "both"]
    print("\nTie-out against the R export")
    print(f"  rows in both: {len(both):,} | only in Python: {(j['_merge'] == 'left_only').sum():,} "
          f"| only in R: {(j['_merge'] == 'right_only').sum():,}")
    print(f"  {'column':<16}{'max |diff|':>14}{'rows differing':>16}")
    worst = 0
    for c in OUT_COLS:
        if c in key:
            continue
        a, b = both[f"{c}_py"], both[f"{c}_r"]
        if c in ("gender", "frequency"):
            n_bad, big = int((a.astype(str) != b.astype(str)).sum()), None
        else:
            a, b = a.astype(float), b.astype(float)
            ok = np.isclose(a, b, rtol=0, atol=tol, equal_nan=True)
            n_bad, big = int((~ok).sum()), float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        worst += n_bad
        shown = f"{big:>14.6g}" if big is not None else f"{'-':>14}"
        print(f"  {c:<16}{shown}{n_bad:>16,}")
    verdict = "MATCH" if worst == 0 and (j["_merge"] == "both").all() else "DIFFERENCES FOUND"
    print(f"  Result: {verdict}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path, help="folder with account, client, disp, card, loan")
    ap.add_argument("--trans", required=True, type=Path, help="the full transaction file")
    ap.add_argument("--out", type=Path, default=Path("model_df_py.csv"))
    ap.add_argument("--compare-to", type=Path, help="model_df.csv exported from R, to tie out against")
    args = ap.parse_args()

    df = build_model_df(args.data_dir.expanduser(), args.trans.expanduser())
    df.to_csv(args.out, index=False)
    months = pd.to_datetime(df["month"])
    print(f"\nWrote {args.out}: {len(df):,} rows, {df['account_id'].nunique():,} accounts, "
          f"{months.min():%Y-%m} to {months.max():%Y-%m}")
    print(f"  with a loan payment: {(df['loan_payment'] > 0).mean():.1%} of rows | "
          f"with a card: {df['has_card'].mean():.1%}")
    if months.min().year < 1993 or months.max().year > 1998:
        print("  Warning: dates fall outside 1993-1998; check how the date columns were parsed.")

    if args.compare_to:
        compare(df, args.compare_to.expanduser())


if __name__ == "__main__":
    main()
