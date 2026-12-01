
from pathlib import Path

import joblib
import streamlit as st

from balance_model import DEFAULT_CZK_PER_USD, FREQ_CHOICES, TEMPLATE, predict_next_balance, usd

MODEL_FILE = Path(__file__).parent / "balance_model.joblib"

st.set_page_config(page_title="Next-month balance", page_icon="💰", layout="centered")
st.title("Next-month balance predictor")
st.caption("Quantile random forest trained on every year of the Berka bank data (1993–1998). "
           "All amounts are in US dollars, converted from koruna at the rate in the sidebar. "
           "They are 1990s dollars, not adjusted for inflation.")


@st.cache_resource
def get_bundle():
    return joblib.load(MODEL_FILE)


if not MODEL_FILE.exists():
    st.error("balance_model.joblib was not found next to berka_app.py. "
             "Run `python balance_model.py train --data model_df.csv` first.")
    st.stop()

bundle = get_bundle()

with st.sidebar:
    st.header("Exchange rate")
    rate = st.number_input("Koruna per US dollar", min_value=1.0, max_value=100.0, step=0.1,
                           value=float(bundle.get("czk_per_usd", DEFAULT_CZK_PER_USD)),
                           help="The Berka data is in koruna. 1993–1998 annual averages ran from about "
                                "26.5 to 32.3. This only changes units, so it needs no retraining.")
    st.header("About the model")
    st.write(f"Fit on all {bundle['n_rows']:,} account-months, "
             f"{bundle.get('first_month', '1993')[:7]} to {bundle['trained_through'][:7]}.")
    h = bundle.get("holdout")
    if h:
        st.write(f"**Check on {h['year']}** (a separate model fit on earlier years only)")
        st.table({"Model": {k: usd(v / rate) for k, v in h["model"].items()},
                  "Last month's balance": {k: usd(v / rate) for k, v in h["naive"].items()}})
        st.write(f"The 10th–90th range contained the actual balance {h['coverage_10_90']:.0%} of the time.")
    st.caption("Not meant for other banks or eras.")

T = TEMPLATE


def money(label, value, **kw):
    return st.number_input(label, value=float(value), step=10.0, format="%.2f", **kw)


with st.form("inputs"):
    st.subheader("Balances")
    c1, c2, c3 = st.columns(3)
    with c1:
        bal1 = money("End of last month", T["balance_last_month"])
    with c2:
        bal2 = money("End of month before", T["balance_2_months_ago"])
    with c3:
        avg = money("Average of all month-ends to date", T["avg_balance_to_date"])

    st.subheader("Last 3 months (newest first)")
    st.caption("Credits = all money in. Debits = all money out (withdrawals, transfers, fees, payments).")
    cols = st.columns(3)
    labels = ["Last month", "2 months ago", "3 months ago"]
    credits, debits = [], []
    for i, col in enumerate(cols):
        with col:
            credits.append(money(f"Credits, {labels[i].lower()}", T["credits_last_3_months"][i], min_value=0.0))
            debits.append(money(f"Debits, {labels[i].lower()}", T["debits_last_3_months"][i], min_value=0.0))

    st.subheader("Last month's details")
    d1, d2, d3 = st.columns(3)
    with d1:
        ntrans = st.number_input("Number of transactions", value=int(T["transactions_last_month"]),
                                 min_value=0, step=1)
        pension = money("Pension credited", T["pension_last_month"], min_value=0.0)
    with d2:
        household = money("Household (SIPO) payments", T["household_payments_last_month"], min_value=0.0)
        loan_paid = money("Loan payments", T["loan_payments_last_month"], min_value=0.0)
    with d3:
        insurance = money("Insurance payments", T["insurance_payments_last_month"], min_value=0.0)
        interest = st.number_input("Interest credited", value=float(T["interest_credited_last_month"]),
                                   min_value=0.0, step=0.5, format="%.2f")

    st.subheader("Account")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        loan_next = money("Loan payment due next month", T["loan_payment_next_month"], min_value=0.0)
    with e2:
        gender = st.selectbox("Gender", ["F", "M"])
    with e3:
        freq = st.selectbox("Statement frequency", list(FREQ_CHOICES))
    with e4:
        card = st.checkbox("Has a card next month", value=T["has_card_next_month"])

    submitted = st.form_submit_button("Predict next month's balance", type="primary")

if submitted:
    inputs = {
        "balance_last_month": bal1,
        "balance_2_months_ago": bal2,
        "avg_balance_to_date": avg,
        "credits_last_3_months": credits,
        "debits_last_3_months": debits,
        "transactions_last_month": ntrans,
        "pension_last_month": pension,
        "household_payments_last_month": household,
        "loan_payments_last_month": loan_paid,
        "insurance_payments_last_month": insurance,
        "interest_credited_last_month": interest,
        "loan_payment_next_month": loan_next,
        "has_card_next_month": card,
        "gender": gender,
        "statement_frequency": freq,
    }
    try:
        res = predict_next_balance(bundle, inputs, czk_per_usd=rate)
    except (KeyError, ValueError) as e:
        st.error(f"Input problem: {e}")
    else:
        lo, hi = res["range_10_90"]
        m1, m2 = st.columns(2)
        m1.metric("Predicted balance next month", usd(res["predicted_balance"]),
                  delta=f"{usd(res['predicted_change'], signed=True)} vs last month")
        m2.metric("Rough 80% range", f"{usd(lo)} to {usd(hi)}")
        for note in res["notes"]:
            st.warning(note)
        st.caption("The point forecast is the model's median. The range comes from the 10th and 90th "
                   "percentiles; check the coverage figure in the sidebar to see how well it held up on "
                   "the holdout year.")
