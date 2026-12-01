#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor

MODEL_PATH = Path("balance_model.joblib")
QUANTILES = [0.1, 0.5, 0.9] 
DEFAULT_CZK_PER_USD = 29.3
MONEY_KEYS = [
    "balance_last_month", "balance_2_months_ago", "avg_balance_to_date",
    "pension_last_month", "household_payments_last_month", "loan_payments_last_month",
    "insurance_payments_last_month", "interest_credited_last_month", "loan_payment_next_month",
]
MONEY_LISTS = ["credits_last_3_months", "debits_last_3_months"]

# --------------------------------------------------------------------------
# Features. These must match the columns exported from R (see `train` help).
# --------------------------------------------------------------------------
NUMERIC = [
    "bal_lag1", "bal_lag2", "credits_lag1", "debits_lag1", "credits_avg3",
    "debits_avg3", "bal_mean_prior", "ntrans_lag1", "loan_payment",
    "pension_lag1", "household_lag1", "loanpay_lag1", "insurance_lag1",
    "interest_lag1",
]

FREQ_COLS = {
    "issuance after transaction": "freq_after_transaction",
    "monthly issuance": "freq_monthly",
    "weekly issuance": "freq_weekly",
}
FREQ_CHOICES = {
    "monthly": "monthly issuance",
    "weekly": "weekly issuance",
    "after_transaction": "issuance after transaction",
}
FEATURES = NUMERIC + ["has_card", "is_male"] + list(FREQ_COLS.values())


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw columns (R names) into the numeric matrix the forest uses."""
    X = df[NUMERIC].astype(float).copy()
    X["has_card"] = df["has_card"].astype(int)
    X["is_male"] = (df["gender"].astype(str).str.upper().str[0] == "M").astype(int)
    for label, col in FREQ_COLS.items():
        X[col] = (df["frequency"] == label).astype(int)
    return X[FEATURES]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def metrics(actual, pred):
    err = np.abs(np.asarray(actual) - np.asarray(pred))
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAE": float(err.mean()),
            "MedAE": float(np.median(err))}


def make_forest(trees, seed):
    return RandomForestQuantileRegressor(
        n_estimators=trees,
        max_features=7,          
        min_samples_split=50,    
        max_samples_leaf=None,   
                            
        default_quantiles=0.5,
        n_jobs=-1,
        random_state=seed,
    )


def train(args):
    rate = args.czk_per_usd
    df = pd.read_csv(args.data, parse_dates=["month"])
    needed = NUMERIC + ["has_card", "gender", "frequency", "end_balance", "month"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns in {args.data}: {missing}")

    before = len(df)
    df = df.dropna(subset=needed)
    df = df[df["frequency"].isin(FREQ_COLS)].copy()
    print(f"Rows: {len(df):,} usable of {before:,}")

    df["bal_change"] = df["end_balance"] - df["bal_lag1"]
    holdout = None

    if not args.no_holdout:
        cut = pd.Timestamp(f"{args.holdout_year}-01-01")
        tr, te = df[df["month"] < cut], df[df["month"] >= cut]
        if len(te):
            forest = make_forest(args.trees, args.seed)
            forest.fit(build_features(tr), tr["bal_change"])
            q = forest.predict(build_features(te), quantiles=QUANTILES)
            pred = te["bal_lag1"].to_numpy() + q[:, 1]
            lo = te["bal_lag1"].to_numpy() + q[:, 0]
            hi = te["bal_lag1"].to_numpy() + q[:, 2]
            coverage = float(np.mean((te["end_balance"] >= lo) & (te["end_balance"] <= hi)))
            holdout = {"model": metrics(te["end_balance"], pred),
                       "naive": metrics(te["end_balance"], te["bal_lag1"]),
                       "coverage_10_90": coverage,
                       "year": args.holdout_year}   # stored in koruna
            usd = pd.DataFrame({"model": holdout["model"], "naive": holdout["naive"]}).T / rate
            print(f"\nCheck on {args.holdout_year} (a separate model fit on earlier years only), "
                  f"in US dollars at {rate:g} Kc per USD:")
            print(usd.to_string(float_format=lambda v: f"${v:,.0f}"))
            print("In koruna, for comparing with the R results: " +
                  ", ".join(f"{k} {v:,.0f}" for k, v in holdout["model"].items()))
            print(f"The 10th-90th percentile range contained the actual balance "
                  f"{coverage:.1%} of the time (80% would be ideal)")
        else:
            print(f"No rows in {args.holdout_year}; skipping the check.")

    forest = make_forest(args.trees, args.seed)
    forest.fit(build_features(df), df["bal_change"])
    first, last = df["month"].min(), df["month"].max()
    bundle = {
        "model": forest,
        "features": FEATURES,
        "first_month": str(first.date()),
        "trained_through": str(last.date()),
        "n_rows": int(len(df)),
        "czk_per_usd": rate,
        "bal_range": (float(df["bal_lag1"].quantile(0.005)),
                      float(df["bal_lag1"].quantile(0.995))),
        "holdout": holdout,
    }
    joblib.dump(bundle, args.out, compress=3)
    print(f"\nFinal model fit on ALL {len(df):,} rows, {first:%Y-%m} to {last:%Y-%m} "
          f"(every year, including {last.year}).")
    print(f"Saved model to {args.out}")


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
TEMPLATE = {
    "balance_last_month": 1050.0,
    "balance_2_months_ago": 1010.0,
    "avg_balance_to_date": 930.0,
    "credits_last_3_months": [450.0, 410.0, 430.0],
    "debits_last_3_months": [410.0, 370.0, 420.0],
    "transactions_last_month": 6,
    "pension_last_month": 0.0,
    "household_payments_last_month": 115.0,
    "loan_payments_last_month": 0.0,
    "insurance_payments_last_month": 0.0,
    "interest_credited_last_month": 1.5,
    "loan_payment_next_month": 0.0,
    "has_card_next_month": False,
    "gender": "F",
    "statement_frequency": "monthly",
}


def money_to_czk(x: dict, rate: float) -> dict:
    """Convert every dollar amount in the friendly inputs to koruna."""
    y = dict(x)
    for k in MONEY_KEYS:
        y[k] = float(x[k]) * rate
    for k in MONEY_LISTS:
        y[k] = [float(v) * rate for v in x[k]]
    return y


def usd(v: float, signed: bool = False) -> str:
    sign = "-" if v < 0 else ("+" if signed else "")
    return f"{sign}${abs(v):,.0f}"


def to_model_inputs(x: dict) -> dict:
    """Convert the friendly input dict into the model's raw feature names."""
    credits, debits = list(x["credits_last_3_months"]), list(x["debits_last_3_months"])
    if len(credits) != 3 or len(debits) != 3:
        raise ValueError("credits_last_3_months and debits_last_3_months need 3 values each (newest first).")
    flows = [*credits, *debits, x["transactions_last_month"], x["pension_last_month"],
             x["household_payments_last_month"], x["loan_payments_last_month"],
             x["insurance_payments_last_month"], x["interest_credited_last_month"],
             x["loan_payment_next_month"]]
    if min(flows) < 0:
        raise ValueError("Credits, debits, counts and payments must be zero or positive.")
    if x["statement_frequency"] not in FREQ_CHOICES:
        raise ValueError(f"statement_frequency must be one of {list(FREQ_CHOICES)}.")
    if str(x["gender"]).upper()[:1] not in ("M", "F"):
        raise ValueError("gender must be M or F.")
    return {
        "bal_lag1": x["balance_last_month"],
        "bal_lag2": x["balance_2_months_ago"],
        "bal_mean_prior": x["avg_balance_to_date"],
        "credits_lag1": credits[0],
        "debits_lag1": debits[0],
        "credits_avg3": float(np.mean(credits)),
        "debits_avg3": float(np.mean(debits)),
        "ntrans_lag1": x["transactions_last_month"],
        "pension_lag1": x["pension_last_month"],
        "household_lag1": x["household_payments_last_month"],
        "loanpay_lag1": x["loan_payments_last_month"],
        "insurance_lag1": x["insurance_payments_last_month"],
        "interest_lag1": x["interest_credited_last_month"],
        "loan_payment": x["loan_payment_next_month"],
        "has_card": bool(x["has_card_next_month"]),
        "gender": x["gender"],
        "frequency": FREQ_CHOICES[x["statement_frequency"]],
    }


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        sys.exit(f"{path} not found. Run:  python balance_model.py train --data model_df.csv")
    return joblib.load(path)


def predict_next_balance(bundle: dict, friendly_inputs: dict, czk_per_usd: float = None) -> dict:
    """Inputs in US dollars -> predicted balance next month in US dollars, plus a rough 80% range."""
    rate = czk_per_usd or bundle.get("czk_per_usd", DEFAULT_CZK_PER_USD)
    raw = to_model_inputs(money_to_czk(friendly_inputs, rate))  
    q = bundle["model"].predict(build_features(pd.DataFrame([raw])), quantiles=QUANTILES)[0]
    last = float(raw["bal_lag1"])

    notes = []
    lo, hi = bundle["bal_range"]
    if not lo <= last <= hi:
        notes.append(f"Last month's balance is outside the range the model was trained on "
                     f"(about {usd(lo / rate)} to {usd(hi / rate)}); the forest cannot extrapolate, "
                     f"so treat this forecast with extra caution.")
    implied = friendly_inputs["balance_last_month"] - friendly_inputs["balance_2_months_ago"]
    reported = friendly_inputs["credits_last_3_months"][0] - friendly_inputs["debits_last_3_months"][0]
    if abs(implied - reported) > max(1.0, 0.01 * abs(reported)):
        notes.append(f"Last month's balance change ({usd(implied)}) does not equal credits minus debits "
                     f"({usd(reported)}). Check the numbers you entered.")
    return {
        "predicted_balance": (last + float(q[1])) / rate,
        "predicted_change": float(q[1]) / rate,
        "range_10_90": ((last + float(q[0])) / rate, (last + float(q[2])) / rate),
        "czk_per_usd": rate,
        "notes": notes,
    }


# ---- interactive prompts ----
def ask_float(prompt, minimum=None):
    while True:
        s = input(f"{prompt}: ").replace(",", "").strip()
        try:
            v = float(s)
        except ValueError:
            print("  Please enter a number.")
            continue
        if minimum is not None and v < minimum:
            print(f"  Must be at least {minimum:g}.")
            continue
        return v


def ask_three(prompt):
    while True:
        parts = [p for p in input(f"{prompt}: ").replace(",", " ").split() if p]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            vals = []
        if len(vals) == 3 and min(vals) >= 0:
            return vals
        print("  Enter three non-negative numbers separated by spaces, newest month first.")


def ask_choice(prompt, options):
    while True:
        s = input(f"{prompt} ({'/'.join(options)}): ").strip().lower()
        if s in options:
            return s
        print(f"  Please type one of: {', '.join(options)}")


def ask_inputs():
    print("\nEnter the account's recent history. All amounts are in US dollars.")
    print("'Credits' = all money in (including pension and interest);")
    print("'debits' = all money out (withdrawals, transfers, fees, payments).\n")
    return {
        "balance_last_month": ask_float("Balance at the end of last month"),
        "balance_2_months_ago": ask_float("Balance at the end of the month before that"),
        "avg_balance_to_date": ask_float("Average of all month-end balances since the account opened"),
        "credits_last_3_months": ask_three("Total credits for the last 3 months, newest first"),
        "debits_last_3_months": ask_three("Total debits for the last 3 months, newest first"),
        "transactions_last_month": ask_float("Number of transactions last month", minimum=0),
        "pension_last_month": ask_float("Pension credited last month (0 if none)", minimum=0),
        "household_payments_last_month": ask_float("Household (SIPO) payments last month", minimum=0),
        "loan_payments_last_month": ask_float("Loan payments last month", minimum=0),
        "insurance_payments_last_month": ask_float("Insurance payments last month", minimum=0),
        "interest_credited_last_month": ask_float("Interest credited last month", minimum=0),
        "loan_payment_next_month": ask_float("Loan payment due next month (0 if none)", minimum=0),
        "has_card_next_month": ask_choice("Will the account have a card next month?", ["yes", "no"]) == "yes",
        "gender": ask_choice("Account holder gender", ["m", "f"]).upper(),
        "statement_frequency": ask_choice("Statement frequency", list(FREQ_CHOICES)),
    }


def show(result):
    lo, hi = result["range_10_90"]
    print("\n" + "=" * 52)
    print(f"Predicted balance next month: {usd(result['predicted_balance']):>12}")
    print(f"Expected change:              {usd(result['predicted_change'], signed=True):>12}")
    print(f"Rough 80% range:              {usd(lo)} to {usd(hi)}")
    print("=" * 52)
    print(f"(converted at {result['czk_per_usd']:g} Kc per USD)")
    for n in result["notes"]:
        print(f"Note: {n}")


def predict_cmd(args):
    bundle = load_model(args.model)
    inputs = json.load(open(args.json)) if args.json else ask_inputs()
    try:
        result = predict_next_balance(bundle, inputs, args.czk_per_usd)
    except (KeyError, ValueError) as e:
        sys.exit(f"Input problem: {e}")
    show(result)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="fit the model from the table exported from R")
    t.add_argument("--data", required=True, help="CSV exported from R's model_df")
    t.add_argument("--out", default=str(MODEL_PATH))
    t.add_argument("--holdout-year", type=int, default=1998)
    t.add_argument("--no-holdout", action="store_true",
                   help="skip the check on a held-out year (the saved model uses all years either way)")
    t.add_argument("--czk-per-usd", type=float, default=DEFAULT_CZK_PER_USD,
                   help=f"koruna per dollar (default {DEFAULT_CZK_PER_USD})")
    t.add_argument("--trees", type=int, default=300)
    t.add_argument("--seed", type=int, default=1)
    t.set_defaults(func=train)

    r = sub.add_parser("predict", help="predict next month's balance")
    r.add_argument("--model", default=str(MODEL_PATH))
    r.add_argument("--json", help="read inputs from a JSON file instead of prompting")
    r.add_argument("--czk-per-usd", type=float, default=None,
                   help="override the exchange rate saved with the model")
    r.set_defaults(func=predict_cmd)

    tp = sub.add_parser("template", help="print an example inputs.json")
    tp.set_defaults(func=lambda a: print(json.dumps(TEMPLATE, indent=2)))

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
