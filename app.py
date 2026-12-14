"""Loan Default Risk Advisor
QM 38900 Individual Project (Injae Choi)

A Streamlit app that scores a loan application's probability of default with a
gradient boosting model trained on Lending Club loans (2012-2014, tested on 2015),
explains the score by groups of risk drivers, and uses an LLM (Groq) to write a
plain-language explanation for a loan officer.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).parent
ORANGE, GREY, BLUE, NAVY = "#C8702A", "#9AA3AD", "#2A6F97", "#1F3A5F"

st.set_page_config(page_title="Loan Default Risk Advisor", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    return {"borrower": joblib.load(ROOT / "model" / "model_borrower.joblib"),
            "full": joblib.load(ROOT / "model" / "model_full.joblib")}


@st.cache_data
def load_meta():
    with open(ROOT / "model" / "meta.json") as f:
        return json.load(f)


@st.cache_data
def load_table(name):
    return pd.read_csv(ROOT / "data" / f"{name}.csv")


@st.cache_data
def load_prompt():
    return (ROOT / "prompts" / "system_prompt.txt").read_text()


MODELS, META = load_models(), load_meta()
REF = META["reference"]
NUM = {"borrower": META["borrower_num"], "full": META["borrower_num"] + META["platform_num"]}
CAT = {"borrower": META["borrower_cat"], "full": META["borrower_cat"] + META["platform_cat"]}

LABELS = {
    "loan_amnt": "Loan amount ($)", "term_months": "Term (months)", "annual_inc": "Annual income ($)",
    "dti": "Debt-to-income ratio (%)", "fico_mean": "FICO score", "emp_length_yrs": "Years employed",
    "credit_history_yrs": "Years of credit history", "delinq_2yrs": "Delinquencies, last 2 years",
    "inq_last_6mths": "Credit inquiries, last 6 months", "open_acc": "Open credit lines",
    "total_acc": "Total credit lines", "pub_rec": "Derogatory public records",
    "pub_rec_bankruptcies": "Bankruptcies", "revol_bal": "Revolving balance ($)",
    "revol_util": "Revolving utilization (%)", "mort_acc": "Mortgage accounts",
    "home_ownership": "Home ownership", "verification_status": "Income verification",
    "purpose": "Loan purpose", "application_type": "Application type",
    "grade": "Lending Club grade", "sub_grade": "Lending Club sub-grade", "int_rate": "Interest rate (%)",
}


def pretty(s):
    return str(s).replace("_", " ").capitalize()


# ---------------------------------------------------------------- state
def set_values(values):
    for k, v in values.items():
        if k in LABELS:
            st.session_state[k] = v
    st.session_state["emp_unknown"] = values.get("emp_length_yrs") is None
    if values.get("emp_length_yrs") is None:
        st.session_state["emp_length_yrs"] = float(REF["emp_length_yrs"])
    st.session_state["explanation"] = None
    st.session_state["sample_name"] = values.get("_name")


def subgrade_changed():
    rate = META.get("rate_by_subgrade", {}).get(st.session_state.get("sub_grade"))
    if rate is not None:
        st.session_state["int_rate"] = float(rate)


def grade_changed():
    subs = [s for s in META["options"]["sub_grade"] if s.startswith(st.session_state["grade"])]
    st.session_state["sub_grade"] = subs[len(subs) // 2]
    subgrade_changed()


if "initialised" not in st.session_state:
    set_values({**REF, "_name": None})
    st.session_state["initialised"] = True


# ---------------------------------------------------------------- scoring
def predict(model_key, row):
    cols = NUM[model_key] + CAT[model_key]
    X = pd.DataFrame([{c: row.get(c) for c in cols}])
    X[NUM[model_key]] = X[NUM[model_key]].astype(float)
    return float(MODELS[model_key].predict_proba(X)[:, 1][0])


def drivers(model_key, row):
    """Change in probability when one group of variables is set to a typical approved applicant's values."""
    base = predict(model_key, row)
    feats = set(NUM[model_key] + CAT[model_key])
    out = []
    for group, members in META["groups"].items():
        members = [m for m in members if m in feats]
        if not members:
            continue
        alt = dict(row)
        for m in members:
            alt[m] = REF[m]
        out.append({"group": group, "pp": 100 * (base - predict(model_key, alt)), "members": members})
    return sorted(out, key=lambda d: -abs(d["pp"]))


def band_of(p, model_key):
    bands = load_table("bands")
    for b in META["bands"]:
        if b["low"] <= p < b["high"] or (b["high"] >= 1 and p >= b["low"]):
            r = bands[(bands["model"] == model_key) & (bands["band"] == b["band"])].iloc[0]
            return b["band"], float(r["observed_default_pct"]), float(r["share_of_loans_pct"])
    return "Unknown", float("nan"), float("nan")


# ---------------------------------------------------------------- LLM
GROQ_URL = "https://api.groq.com/openai/v1"


class GroqError(Exception):
    pass


def groq_headers():
    key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    if not key:
        raise GroqError("no GROQ_API_KEY in Streamlit secrets")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "loan-default-risk-advisor/1.0"}


@st.cache_data(ttl=3600, show_spinner=False)
def available_models(_headers_key):
    """Chat models this Groq key can use, best models first."""
    r = requests.get(f"{GROQ_URL}/models", headers=groq_headers(), timeout=15)
    if r.status_code != 200:
        return []
    ids = [m.get("id", "") for m in r.json().get("data", []) if m.get("active", True)]
    ids = [i for i in ids if not any(w in i for w in ("whisper", "tts", "guard", "embed", "vision"))]
    rank = lambda i: (("gpt-oss-120b" not in i), ("gpt-oss" not in i), ("70b" not in i and "120b" not in i), i)
    return sorted(ids, key=rank)


def post_chat(model, context):
    body = {"model": model, "temperature": 0.2, "max_tokens": 450,
            "messages": [{"role": "system", "content": load_prompt()},
                         {"role": "user", "content": json.dumps(context, indent=1)}]}
    if "gpt-oss" in model:  # reasoning model: keep its thinking short and leave room for the answer
        body.update({"reasoning_effort": "low", "max_tokens": 1500})
    return requests.post(f"{GROQ_URL}/chat/completions", headers=groq_headers(), timeout=40, json=body)


def call_groq(context):
    """Returns (text, model used). Falls back to another available model if the configured one is refused."""
    wanted = str(st.secrets.get("GROQ_MODEL", "openai/gpt-oss-120b")).strip()
    tried, last = [], None
    candidates = [wanted]
    for _ in range(4):
        if not candidates:
            break
        model = candidates.pop(0)
        if model in tried:
            continue
        tried.append(model)
        r = post_chat(model, context)
        if r.status_code == 200:
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if text:
                return text, model
            last = f"empty answer from {model}"
            continue
        try:
            msg = r.json().get("error", {}).get("message", "")
        except ValueError:
            msg = r.text
        last = f"HTTP {r.status_code}: {msg[:160]}"
        if r.status_code in (400, 404) and len(tried) == 1:  # model name refused: try what this key can use
            candidates = [m for m in available_models("k") if m not in tried][:3]
        elif r.status_code != 404:
            break
    raise GroqError(last or "no model available")


def template_explanation(ctx):
    top = [d for d in ctx["risk_drivers"] if d["change_pp"] > 0][:2]
    low = [d for d in ctx["risk_drivers"] if d["change_pp"] < 0][:1]
    s = (f"Summary: The model estimates a {ctx['probability_of_default_pct']}% probability of default, "
         f"in the {ctx['risk_band']} band, where {ctx['band_observed_default_pct']}% of 2015 loans defaulted. "
         f"The median applicant scores {ctx['median_applicant_pct']}%.\n\n")
    if top:
        s += "Main risk drivers: " + " ".join(
            f"{d['group']} adds {d['change_pp']} points." for d in top)
    if low:
        s += f" {low[0]['group']} lowers the score by {abs(low[0]['change_pp'])} points."
    s += ("\n\nWhat to check next: confirm income and current debts, and review whether a smaller amount "
          "or shorter term would fit. The score supports the decision; the loan officer makes it.")
    return s


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    use_platform = st.toggle("Include Lending Club grade and interest rate", value=False,
                             help="Off: the score uses only information from the application (borrower-only model). "
                                  "On: it also uses the platform's own grade and rate (platform model).")
    model_key = "full" if use_platform else "borrower"
    lgd = st.slider("Share of principal lost if a loan defaults (assumption)", 30, 100, 70, 5, format="%d%%",
                    help="Used only for the expected-loss figure. Set it to your own recovery experience.")
    st.divider()
    st.caption("Model: gradient boosting trained on 411,274 Lending Club loans issued 2012-2014 "
               "and tested on 375,546 loans issued in 2015. Location variables are not used.")
    st.caption("Decision support only. A person makes the lending decision.")

st.title("Loan Default Risk Advisor")
st.markdown("Estimate the chance that a consumer loan will not be repaid, see what drives it, "
            "and get a plain-language explanation for the credit decision.")

tab1, tab2, tab3 = st.tabs(["Loan assessment", "Portfolio insights", "Model performance"])

# ================================================================ TAB 1
with tab1:
    st.subheader("1. Enter an application or load an example")
    bcols = st.columns(3)
    for col, name in zip(bcols, META["samples"]):
        col.button(name, width="stretch", on_click=set_values,
                   args=({**META["samples"][name], "_name": name},))
    if st.session_state.get("sample_name"):
        smp = META["samples"][st.session_state["sample_name"]]
        st.caption(f"Loaded: {st.session_state['sample_name']}, a real 2015 loan. "
                   f"Actual outcome: **{smp['actual_outcome']}**.")

    opts = META["options"]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input(LABELS["loan_amnt"], 1000.0, 40000.0, step=500.0, key="loan_amnt", format="%.0f")
        st.selectbox(LABELS["term_months"], [36.0, 60.0], key="term_months", format_func=lambda v: f"{int(v)} months")
        st.selectbox(LABELS["purpose"], opts["purpose"], key="purpose", format_func=pretty)
    with c2:
        st.number_input(LABELS["annual_inc"], 0.0, 2_000_000.0, step=1000.0, key="annual_inc", format="%.0f")
        st.number_input(LABELS["dti"], 0.0, 60.0, step=0.5, key="dti")
        st.selectbox(LABELS["verification_status"], opts["verification_status"], key="verification_status")
    with c3:
        st.slider(LABELS["fico_mean"], 662.0, 850.0, step=1.0, key="fico_mean", format="%.0f")
        st.number_input(LABELS["revol_util"], 0.0, 150.0, step=1.0, key="revol_util")
        st.selectbox(LABELS["home_ownership"], opts["home_ownership"], key="home_ownership", format_func=pretty)

    with st.expander("More credit details (pre-filled with typical values)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            st.number_input(LABELS["emp_length_yrs"], 0.0, 10.0, step=1.0, key="emp_length_yrs",
                            help="10 means 10 years or more.")
            st.checkbox("Employment length not reported", key="emp_unknown")
            st.number_input(LABELS["credit_history_yrs"], 0.0, 70.0, step=0.5, key="credit_history_yrs")
            st.number_input(LABELS["revol_bal"], 0.0, 1_000_000.0, step=500.0, key="revol_bal", format="%.0f")
        with a2:
            st.number_input(LABELS["inq_last_6mths"], 0.0, 10.0, step=1.0, key="inq_last_6mths")
            st.number_input(LABELS["delinq_2yrs"], 0.0, 30.0, step=1.0, key="delinq_2yrs")
            st.number_input(LABELS["pub_rec"], 0.0, 30.0, step=1.0, key="pub_rec")
            st.number_input(LABELS["pub_rec_bankruptcies"], 0.0, 10.0, step=1.0, key="pub_rec_bankruptcies")
        with a3:
            st.number_input(LABELS["open_acc"], 0.0, 90.0, step=1.0, key="open_acc")
            st.number_input(LABELS["total_acc"], 1.0, 170.0, step=1.0, key="total_acc")
            st.number_input(LABELS["mort_acc"], 0.0, 40.0, step=1.0, key="mort_acc")

    if use_platform:
        st.markdown("**Platform pricing** (used by the platform model only)")
        p1, p2, p3 = st.columns(3)
        p1.selectbox(LABELS["grade"], opts["grade"], key="grade", on_change=grade_changed)
        subs = [s for s in opts["sub_grade"] if s.startswith(st.session_state["grade"])]
        if st.session_state.get("sub_grade") not in subs:
            st.session_state["sub_grade"] = subs[len(subs) // 2]
        p2.selectbox(LABELS["sub_grade"], subs, key="sub_grade", on_change=subgrade_changed)
        p3.number_input(LABELS["int_rate"], 5.0, 31.0, step=0.1, key="int_rate",
                        help="Set to the platform's typical rate for the sub-grade; you can change it.")

    row = {k: st.session_state.get(k, REF.get(k)) for k in LABELS}
    row["application_type"] = "Individual"
    if st.session_state.get("emp_unknown"):
        row["emp_length_yrs"] = np.nan

    # ---------------- results
    p = predict(model_key, row)
    p_typ = predict(model_key, REF)
    band, band_rate, band_share = band_of(p, model_key)
    el = p * row["loan_amnt"] * lgd / 100
    drv = drivers(model_key, row)

    st.subheader("2. Risk assessment")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Probability of default", f"{100 * p:.1f}%",
              delta=(f"{100 * (p - p_typ):+.1f} pts vs median applicant" if abs(p - p_typ) >= 0.0005 else None),
              delta_color="inverse")
    m2.metric("Risk band", band, help="Bands: Low under 10%, Moderate 10-20%, High 20-30%, Very high 30% and above.")
    m3.metric("Observed default rate in this band", f"{band_rate:.1f}%",
              help=f"Share of 2015 test loans in the {band} band that defaulted. {band_share:.1f}% of 2015 loans fell in this band.")
    m4.metric("Expected loss", f"${el:,.0f}", help=f"Probability of default x loan amount x {lgd}% loss assumption.")

    left, right = st.columns([3, 2])
    with left:
        dd = pd.DataFrame([{"Driver": d["group"], "Points": round(d["pp"], 1)} for d in drv])
        fig = go.Figure(go.Bar(
            x=dd["Points"], y=dd["Driver"], orientation="h",
            marker_color=[ORANGE if v > 0 else BLUE for v in dd["Points"]],
            text=[f"{v:+.1f}" for v in dd["Points"]], textposition="outside", cliponaxis=False))
        span = max(5.0, float(dd["Points"].abs().max()) * 1.35)
        fig.update_layout(title="What moves this score (percentage points vs the median applicant)",
                          height=340, margin=dict(l=10, r=40, t=50, b=10), font=dict(size=14),
                          yaxis=dict(autorange="reversed"),
                          xaxis=dict(range=[min(-span * 0.4, float(dd["Points"].min()) * 1.5), span],
                                     title="Orange raises risk, blue lowers it", zeroline=True))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**How to read this**")
        st.markdown(
            f"- The **median applicant** (every detail at its middle value) scores **{100 * p_typ:.1f}%**. "
            "That is below the 18.6% average, because a minority of high-risk loans pulls the average up.\n"
            "- Each bar shows how much one group of details moves this applicant's score "
            "away from the median applicant.\n"
            "- The bars are approximate and do not add up exactly, because details interact.")
        model_name = "Platform model (with grade and rate)" if use_platform else "Borrower-only model"
        st.caption(f"Scored with: {model_name}.")

    st.subheader("3. Plain-language explanation")
    ctx = {
        "application": {LABELS[k]: (None if (isinstance(v, float) and np.isnan(v)) else v)
                        for k, v in row.items() if k in NUM[model_key] + CAT[model_key] and k != "application_type"},
        "model": "platform" if use_platform else "borrower-only",
        "probability_of_default_pct": round(100 * p, 1),
        "risk_band": band, "band_observed_default_pct": round(band_rate, 1),
        "median_applicant_pct": round(100 * p_typ, 1),
        "risk_drivers": [{"group": d["group"], "change_pp": round(d["pp"], 1)} for d in drv],
        "expected_loss_usd": round(el), "loss_given_default_assumption_pct": lgd,
    }
    q = st.text_input("Optional follow-up question for the assistant",
                      placeholder="e.g. What would change if the term were 36 months?")
    if st.button("Explain this result", type="primary"):
        c = dict(ctx)
        if q.strip():
            c["question"] = q.strip()
        with st.spinner("Writing the explanation..."):
            try:
                text, used = call_groq(c)
                st.session_state["explanation"] = (text, f"Generated by {used} via Groq. Check it against the numbers above.")
            except Exception as e:  # rate limit, no key, network
                st.session_state["explanation"] = (template_explanation(ctx),
                                                   f"AI assistant unavailable ({str(e)[:200]}); showing the standard template.")
    if st.session_state.get("explanation"):
        text, note = st.session_state["explanation"]
        st.info(text)
        st.caption(note)

# ================================================================ TAB 2
with tab2:
    st.subheader("What the 2012-2015 loan book shows")
    st.caption("786,820 Lending Club loans issued 2012-2015 with a known outcome (repaid or defaulted).")
    g = load_table("grade")
    yr = load_table("year")
    bins = load_table("borrower_bins")
    ov = load_table("overlap").set_index("variable")

    r1a, r1b = st.columns(2)
    with r1a:
        a, gg = g.iloc[0], g.iloc[-1]
        fig = px.bar(g, x="grade", y="default_rate_pct", text="default_rate_pct",
                     color_discrete_sequence=[ORANGE])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(title=f"Default rate climbs from {a.default_rate_pct}% (grade A) to {gg.default_rate_pct}% (grade G)",
                          yaxis_title="Default rate (%)", xaxis_title="Lending Club grade", font=dict(size=14), height=400)
        st.plotly_chart(fig, width="stretch")
    with r1b:
        names = {"fico_mean": "FICO score", "dti": "Debt-to-income (%)", "annual_inc": "Annual income",
                 "revol_util": "Revolving utilization (%)", "inq_last_6mths": "Inquiries, last 6 months"}
        var = st.selectbox("Borrower variable", list(names), format_func=names.get)
        t = bins[bins["variable"] == var]
        fig = px.bar(t, x="bin", y="default_rate_pct", text="default_rate_pct", color_discrete_sequence=[NAVY],
                     hover_data={"loans": ":,"})
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        lo, hi = t["default_rate_pct"].min(), t["default_rate_pct"].max()
        fig.update_layout(title=f"{names[var]}: default rate ranges from {lo}% to {hi}% across groups",
                          yaxis_title="Default rate (%)", xaxis_title=names[var], font=dict(size=14), height=400)
        st.plotly_chart(fig, width="stretch")

    r2a, r2b = st.columns(2)
    with r2a:
        keep = ["grade (A=1..G=7)", "int_rate", "fico_mean", "dti", "default"]
        m = ov.loc[keep, keep]
        nice = ["Grade", "Interest rate", "FICO", "Debt-to-income", "Default"]
        fig = px.imshow(m.values, x=nice, y=nice, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1)
        fig.update_layout(title=f"Grade and rate overlap ({m.loc['grade (A=1..G=7)', 'int_rate']:.2f}); "
                                f"FICO much less ({m.loc['grade (A=1..G=7)', 'fico_mean']:.2f})",
                          font=dict(size=13), height=430, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Rank correlation (Spearman). 1 = always move together, 0 = unrelated, negative = opposite directions.")
    with r2b:
        fig = px.line(yr, x="year", y="default_rate_pct", markers=True, text="default_rate_pct",
                      color_discrete_sequence=[ORANGE])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="top center")
        fig.update_layout(title=f"Defaults rose from {yr.iloc[0].default_rate_pct}% ({int(yr.iloc[0].year)}) "
                                f"to {yr.iloc[-1].default_rate_pct}% ({int(yr.iloc[-1].year)})",
                          yaxis=dict(title="Default rate (%)", range=[0, 25]), xaxis=dict(dtick=1, title="Year issued"),
                          font=dict(size=14), height=430)
        st.plotly_chart(fig, width="stretch")

# ================================================================ TAB 3
with tab3:
    res = load_table("results")
    rq3 = load_table("rq3").set_index("features")
    pol = load_table("policy")

    def auc(model, feats):
        return float(res[(res["model"] == model) & (res["features"] == feats)]["test_AUC_2015"].iloc[0])

    st.subheader("Answers to the research questions (2015 test loans)")
    best_full = max(auc("Gradient boosting", "full"), auc("Logistic regression", "full"))
    best_bor = max(auc("Gradient boosting", "borrower"), auc("Logistic regression", "borrower"))
    k1, k2, k3 = st.columns(3)
    k1.metric("RQ1: best model, all origination data", f"AUC {best_full:.3f}",
              help="AUC: chance the model ranks a defaulted loan above a repaid one. 0.5 = coin flip, 1.0 = perfect.")
    k2.metric("RQ2: borrower data only", f"AUC {best_bor:.3f}",
              delta=f"{best_bor - auc('Logistic regression', 'grade only'):+.3f} vs Lending Club grade alone")
    k3.metric("RQ3: borrower model, 2014 vs 2015", f"{rq3.loc['borrower'].iloc[0]:.3f} → {rq3.loc['borrower'].iloc[1]:.3f}",
              help="AUC on the year after training, for a model trained on 2012-2013 (scored on 2014) and on 2012-2014 (scored on 2015).")

    st.markdown("**Model comparison**")
    show = res.rename(columns={"test_AUC_2015": "AUC (2015)", "capture_top20_pct": "Defaults caught in riskiest 20% (%)",
                               "precision_top20_pct": "Default rate inside riskiest 20% (%)"})
    show["features"] = show["features"].map({"borrower": "Borrower data only", "full": "Borrower + grade + rate",
                                             "grade only": "Lending Club grade only"})
    show = show.rename(columns={"model": "Model", "features": "Data used"})
    st.dataframe(show, hide_index=True, width="stretch")

    st.subheader("Lending policy simulator (2015 loans, borrower-only model)")
    top = st.select_slider("Decline the riskiest share of applications", options=pol["decline_top_pct"].tolist(), value=20,
                           format_func=lambda v: f"{v}%")
    r = pol[pol["decline_top_pct"] == top].iloc[0]
    base = pol[pol["decline_top_pct"] == 0].iloc[0]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Defaults avoided", f"{int(r.defaults_avoided):,}")
    s2.metric("Good loans declined", f"{int(r.good_loans_declined):,}")
    s3.metric("Principal of avoided defaults", f"${r.defaulted_principal_avoided_musd:,.1f}M",
              help="Original loan amount of the defaults avoided. The real loss avoided is smaller, because part was repaid before default.")
    s4.metric("Default rate of approved loans", f"{r.approved_default_rate_pct}%",
              delta=f"{r.approved_default_rate_pct - base.approved_default_rate_pct:+.1f} pts", delta_color="inverse")
    st.caption("Every policy trades avoided defaults against good customers turned away. The lender chooses the balance.")

    c1, c2 = st.columns(2)
    with c1:
        cal = load_table("calibration")
        cal = cal[cal["model"].str.startswith("Gradient")]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 60], y=[0, 60], mode="lines", line=dict(dash="dash", color=GREY), name="Perfect match"))
        fig.add_trace(go.Scatter(x=cal["mean_predicted_pct"], y=cal["observed_default_pct"], mode="lines+markers",
                                 marker=dict(size=9, color=ORANGE), name="Model, 2015 loans"))
        fig.update_layout(title="Do predicted probabilities match reality?", xaxis_title="Predicted default probability (%)",
                          yaxis_title="Observed default rate (%)", font=dict(size=14), height=420,
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Each dot is one tenth of 2015 loans, sorted by predicted risk. On average the model predicted "
                   f"{cal['mean_predicted_pct'].mean():.1f}% and {cal['observed_default_pct'].mean():.1f}% defaulted: "
                   "2015 was riskier than the training years, so the ranking held but the level ran low.")
    with c2:
        imp = load_table("importance").head(10).iloc[::-1]
        imp["feature"] = imp["feature"].map(lambda f: LABELS.get(f, f))
        fig = px.bar(imp, x="AUC_drop", y="feature", orientation="h", color_discrete_sequence=[NAVY], text="AUC_drop")
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
        fig.update_layout(title="Most important borrower variables", xaxis_title="Drop in AUC when the variable is shuffled",
                          yaxis_title="", font=dict(size=14), height=420)
        st.plotly_chart(fig, width="stretch")

    with st.expander("By loan term, fairness check, and limitations"):
        st.dataframe(load_table("by_term"), hide_index=True, width="stretch")
        st.dataframe(load_table("fairness"), hide_index=True, width="stretch")
        st.markdown(
            "- **Fairness**: state of residence is excluded because location can stand in for protected characteristics. "
            "The table above shows the accuracy cost of that choice.\n"
            "- **Approved loans only**: the model never saw rejected applicants, so it describes approved borrowers.\n"
            "- **Dated data**: loans were issued 2012-2015; default levels change over time, so the model should be "
            "re-trained on recent loans before real use.\n"
            "- **Decision support**: the score informs a person's decision; it does not replace it.")
