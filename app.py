import re
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
import plotly.graph_objects as go

st.set_page_config(page_title="Hate Speech Detection", page_icon="🛡️", layout="wide")

CLASSES = ["Hate Speech", "Offensive", "Neither"]
COLORS = ["#E5484D", "#F5A524", "#30A46C"]
ICONS = ["🚨", "⚠️", "✅"]

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
footer {visibility: hidden;}
.hero {background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%); padding: 2rem 2.2rem;
       border-radius: 18px; margin-bottom: 1.3rem; box-shadow: 0 8px 24px rgba(79,70,229,.25);}
.hero h1 {color: white; margin: 0; font-size: 2.1rem; font-weight: 800;}
.hero p {color: #E0E7FF; margin: .5rem 0 0 0; font-size: 1.05rem;}
.kpi {background: white; border: 1px solid #E5E7EB; border-radius: 14px; padding: 1rem 1.2rem;
      box-shadow: 0 2px 6px rgba(0,0,0,.05);}
.kpi .l {font-size: .85rem; color: #6B7280;}
.kpi .v {font-size: 1.8rem; font-weight: 800; color: #4F46E5;}
.step {background: white; border: 1px solid #E5E7EB; border-radius: 14px; padding: 1rem;
       text-align: center; height: 100%; box-shadow: 0 2px 6px rgba(0,0,0,.05);}
.step .n {width: 32px; height: 32px; line-height: 32px; border-radius: 50%; background: #4F46E5;
          color: white; font-weight: 700; margin: 0 auto .5rem auto;}
.step .t {font-weight: 700; color: #111827;}
.step .d {font-size: .82rem; color: #6B7280;}
.card {background: white; border: 1px solid #E5E7EB; border-radius: 14px; padding: 1.1rem 1.3rem;
       box-shadow: 0 2px 6px rgba(0,0,0,.05); height: 100%;}
.card h4 {margin: 0 0 .5rem 0; color: #111827;}
.result {border-radius: 16px; padding: 1.3rem 1.6rem; color: white; margin: .8rem 0 1rem 0;
         box-shadow: 0 8px 20px rgba(0,0,0,.15);}
.result .big {font-size: 1.9rem; font-weight: 800;}
.result .sub {opacity: .95; margin-top: .2rem;}
.chip {display: inline-block; padding: .25rem .7rem; border-radius: 999px; margin: .15rem .2rem;
       font-size: .85rem; font-weight: 600;}
div.stButton > button {border-radius: 10px; font-weight: 700; padding: .5rem 1.4rem;}
</style>
""",
    unsafe_allow_html=True,
)


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def kpi(col, label, value):
    col.markdown(
        f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
        unsafe_allow_html=True,
    )


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def style(fig, h=320):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13),
    )
    return fig


def donut(values, title=""):
    fig = go.Figure(go.Pie(labels=CLASSES, values=values, hole=0.6,
                           marker=dict(colors=COLORS), textinfo="percent"))
    fig.update_layout(title=title)
    return style(fig, 330)


def gauge(v):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v, number={"suffix": "%"},
        title={"text": "Hate speech risk"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#4F46E5"},
               "steps": [{"range": [0, 33], "color": "#DCFCE7"},
                         {"range": [33, 66], "color": "#FEF3C7"},
                         {"range": [66, 100], "color": "#FEE2E2"}]},
    ))
    return style(fig, 290)


def clean_text(t):
    t = html.unescape(str(t))
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"\brt\b", " ", t)
    t = t.replace("'", "")
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


@st.cache_resource
def load_assets():
    booster = xgb.Booster()
    booster.load_model("xgb_hate_model.json")
    tfidf = joblib.load("tfidf_vectorizer.joblib")
    return booster, tfidf


@st.cache_data
def load_scores():
    return pd.read_csv("test_scores.csv")


booster, tfidf = load_assets()
names = tfidf.get_feature_names_out()
scores = load_scores()
Y = scores["label"].values
P = scores[["p_hate", "p_offensive", "p_neither"]].values


def get_probs(texts):
    cleaned = [clean_text(t) for t in texts]
    X = tfidf.transform(cleaned)
    probs = booster.predict(xgb.DMatrix(X))
    return cleaned, X, probs


def adjust(probs, boost):
    adj = probs * np.array([boost, 1.0, 1.0])
    return adj / adj.sum(axis=1, keepdims=True)


def decide(probs, boost):
    return adjust(probs, boost).argmax(axis=1)


def eval_scores(boost):
    pred = decide(P, boost)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (Y, pred), 1)
    diag = np.diag(cm).astype(float)
    col, row = cm.sum(axis=0), cm.sum(axis=1)
    prec = np.divide(diag, col, out=np.zeros(3), where=col > 0)
    rec = np.divide(diag, row, out=np.zeros(3), where=row > 0)
    den = prec + rec
    f1 = np.divide(2 * prec * rec, den, out=np.zeros(3), where=den > 0)
    return cm, prec, rec, f1


# ---------------- Sidebar ----------------
st.sidebar.markdown("## 🛡️ Hate Speech Detection")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🔍 Check Text", "📂 Batch Prediction",
     "📊 Model Performance", "📈 Data Insights", "ℹ️ About"],
)
st.sidebar.divider()
boost = st.sidebar.slider("Hate sensitivity", 0.5, 4.0, 1.0, 0.1)
st.sidebar.caption(
    "1.0 = default model decision. Higher = more hate speech caught (higher Recall) "
    "but more false alarms. Lower = fewer false alarms but more hate speech missed."
)

# ---------------- Home ----------------
if page == "🏠 Home":
    hero("🛡️ Hate Speech & Offensive Language Detection",
         "An XGBoost-powered system that reads a tweet or comment and classifies it as "
         "Hate Speech, Offensive Language or Neither.")

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Tweets in dataset", "24,783")
    kpi(c2, "Classes", "3")
    kpi(c3, "Hate speech share", "5.8%")
    kpi(c4, "Hate Recall (XGBoost)", "0.577")

    st.markdown("### How it works")
    steps = [("1", "Clean", "Remove links, usernames, symbols"),
             ("2", "TF-IDF", "Turn words into numbers"),
             ("3", "XGBoost", "Probability for each class"),
             ("4", "Predict", "Highest probability wins"),
             ("5", "Explain", "Show which words mattered")]
    for c, (n, t, d) in zip(st.columns(5), steps):
        c.markdown(
            f'<div class="step"><div class="n">{n}</div><div class="t">{t}</div>'
            f'<div class="d">{d}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Dataset and algorithms")
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(donut([1430, 19190, 4163], "Class distribution"))
    with right:
        card("🌲 Random Forest",
             "Many decision trees vote together.<br>Accuracy <b>0.887</b>, but Hate Recall only <b>0.129</b>.")
        st.write("")
        card("🚀 XGBoost (used in this app)",
             "Trees are built one after another, each fixing the previous mistakes.<br>"
             "Macro F1 <b>0.724</b> and Hate Recall <b>0.577</b>.")
    st.info("Use the menu on the left. Try **Check Text** first.")

# ---------------- Check Text ----------------
elif page == "🔍 Check Text":
    hero("🔍 Check a Text", "Type or paste a tweet or comment and see how the model classifies it.")
    examples = {
        "Choose an example (or type your own)": "",
        "Neutral example": "What a lovely morning, thank you all for the birthday wishes!",
        "Mildly rude example": "you are such an idiot, just shut up",
    }
    choice = st.selectbox("Examples", list(examples.keys()))
    text = st.text_area("Enter a tweet or comment", value=examples[choice], height=120)

    if st.button("Analyze text", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            cleaned, X, probs = get_probs([text])
            if not cleaned[0]:
                st.warning("No readable words found after cleaning. Please try another text.")
            else:
                adj = adjust(probs, boost)[0]
                pred = int(adj.argmax())
                msg = {0: "This text looks like hate speech and should be flagged for review.",
                       1: "This text looks offensive, but not targeted hate speech.",
                       2: "This text looks normal."}[pred]
                st.markdown(
                    f'<div class="result" style="background:{COLORS[pred]}">'
                    f'<div class="big">{ICONS[pred]} {CLASSES[pred]}</div>'
                    f'<div class="sub">Confidence {adj[pred] * 100:.1f}% &nbsp;|&nbsp; {msg}</div></div>',
                    unsafe_allow_html=True,
                )

                left, right = st.columns([3, 2])
                with left:
                    fig = go.Figure(go.Bar(
                        x=adj * 100, y=CLASSES, orientation="h", marker_color=COLORS,
                        text=[f"{v * 100:.1f}%" for v in adj], textposition="outside"))
                    fig.update_layout(title="Class probabilities", xaxis=dict(range=[0, 115]))
                    fig.update_yaxes(autorange="reversed")
                    st.plotly_chart(style(fig, 290))
                with right:
                    st.plotly_chart(gauge(float(adj[0] * 100)))

                st.markdown("### Which words pushed this decision?")
                try:
                    contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0][pred]
                    idx = X.indices
                    feats = pd.Series(contrib[idx], index=[names[i] for i in idx])
                    top = feats.reindex(feats.abs().sort_values(ascending=False).head(8).index)
                    chips = ""
                    for w, v in top.items():
                        bg, fg = ("#FEE2E2", "#B91C1C") if v > 0 else ("#E0E7FF", "#3730A3")
                        chips += f'<span class="chip" style="background:{bg};color:{fg}">{html.escape(w)} ({v:+.2f})</span>'
                    st.markdown(chips, unsafe_allow_html=True)
                    fig = go.Figure(go.Bar(
                        x=top.values[::-1], y=list(top.index)[::-1], orientation="h",
                        marker_color=[COLORS[pred] if v > 0 else "#9CA3AF" for v in top.values[::-1]]))
                    fig.update_layout(title=f"Push towards {CLASSES[pred]} (right) or away (left)")
                    st.plotly_chart(style(fig, 320))
                except Exception:
                    st.caption("Word explanation is not available for this text.")

# ---------------- Batch Prediction ----------------
elif page == "📂 Batch Prediction":
    hero("📂 Batch Prediction", "Upload a CSV with many texts and classify them all at once.")
    st.write("The CSV must have a column named **text**.")
    sample = pd.DataFrame({"text": [
        "What a lovely morning, thank you all for the birthday wishes!",
        "you are such an idiot, just shut up",
        "Match starts at 7 pm today, see you at the ground",
    ]})
    st.download_button("Download sample CSV", sample.to_csv(index=False), file_name="sample_input.csv")

    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        if "text" not in data.columns:
            st.error("The CSV must have a column named 'text'.")
        else:
            data = data.head(5000).copy()
            _, _, probs = get_probs(data["text"].fillna("").tolist())
            adj = adjust(probs, boost)
            pred = adj.argmax(axis=1)
            data["Prediction"] = [CLASSES[i] for i in pred]
            data["p_hate"] = adj[:, 0].round(3)
            data["p_offensive"] = adj[:, 1].round(3)
            data["p_neither"] = adj[:, 2].round(3)

            c1, c2, c3, c4 = st.columns(4)
            kpi(c1, "Texts checked", len(data))
            kpi(c2, "Hate Speech", int((pred == 0).sum()))
            kpi(c3, "Offensive", int((pred == 1).sum()))
            kpi(c4, "Neither", int((pred == 2).sum()))
            st.write("")
            left, right = st.columns([1, 2])
            with left:
                st.plotly_chart(donut([int((pred == i).sum()) for i in range(3)], "Prediction split"))
            with right:
                st.dataframe(data)
            st.download_button("Download results", data.to_csv(index=False),
                               file_name="hate_speech_predictions.csv")
            st.caption("Only the first 5,000 rows are processed.")

# ---------------- Model Performance ----------------
elif page == "📊 Model Performance":
    hero("📊 Model Performance", "Random Forest vs XGBoost, and how the sensitivity slider changes the results.")

    metrics = ["Accuracy", "Macro F1", "Hate Recall", "Hate Precision"]
    rf_vals = [0.887, 0.651, 0.129, 0.514]
    xg_vals = [0.859, 0.724, 0.577, 0.315]
    fig = go.Figure([
        go.Bar(name="Random Forest", x=metrics, y=rf_vals, marker_color="#94A3B8",
               text=rf_vals, textposition="outside"),
        go.Bar(name="XGBoost", x=metrics, y=xg_vals, marker_color="#4F46E5",
               text=xg_vals, textposition="outside"),
    ])
    fig.update_layout(barmode="group", title="Random Forest vs XGBoost (notebook results)",
                      yaxis=dict(range=[0, 1.1]))
    st.plotly_chart(style(fig, 380))
    st.caption("Random Forest has higher accuracy but misses most hate speech. "
               "XGBoost has the better Macro F1 and Hate Recall, so it is used in this app.")

    cm, prec, rec, f1 = eval_scores(boost)
    st.markdown(f"### XGBoost on the test set (hate sensitivity {boost:.1f})")
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Accuracy", f"{np.trace(cm) / cm.sum():.3f}")
    kpi(c2, "Macro F1", f"{f1.mean():.3f}")
    kpi(c3, "Hate Recall", f"{rec[0]:.3f}")
    kpi(c4, "Hate Precision", f"{prec[0]:.3f}")
    st.write("")

    left, right = st.columns(2)
    with left:
        norm = cm / cm.sum(axis=1, keepdims=True)
        fig = go.Figure(go.Heatmap(
            z=norm, x=CLASSES, y=CLASSES, colorscale="Blues", showscale=False,
            text=cm, texttemplate="%{text}", zmin=0, zmax=1))
        fig.update_layout(title="Confusion matrix (rows = actual, columns = predicted)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 360))
    with right:
        rows = []
        for b in np.arange(0.5, 4.01, 0.25):
            _, pr, rc, ff = eval_scores(b)
            rows.append((float(b), pr[0], rc[0], ff.mean()))
        r = pd.DataFrame(rows, columns=["s", "p", "r", "f"])
        fig = go.Figure([
            go.Scatter(x=r["s"], y=r["r"], name="Hate Recall", line=dict(color="#E5484D", width=3)),
            go.Scatter(x=r["s"], y=r["p"], name="Hate Precision", line=dict(color="#4F46E5", width=3)),
            go.Scatter(x=r["s"], y=r["f"], name="Macro F1", line=dict(color="#30A46C", width=3)),
        ])
        fig.update_layout(title="Effect of hate sensitivity", xaxis_title="Sensitivity")
        st.plotly_chart(style(fig, 360))
    st.caption("When sensitivity goes up, Hate Recall goes up but Hate Precision comes down. "
               "A platform chooses the balance.")

# ---------------- Data Insights ----------------
elif page == "📈 Data Insights":
    hero("📈 Data Insights", "What the data looks like and why this problem is hard.")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(donut([1430, 19190, 4163], "Class distribution"))
    with right:
        card("⚠️ The imbalance problem",
             "Hate speech is only <b>5.8%</b> of the data and 77% of tweets are Offensive.<br><br>"
             "A model that always says 'Offensive' gets about 77% accuracy and catches no hate speech. "
             "That is why <b>Macro F1</b> and per-class <b>Recall</b> are used, not accuracy.")

    st.markdown("### Most important words for the model")
    st.caption("These words come from real tweets and can be offensive.")
    gain = booster.get_score(importance_type="gain")
    imp = pd.Series({names[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False).head(15)
    fig = go.Figure(go.Bar(x=imp.values[::-1], y=list(imp.index)[::-1], orientation="h",
                           marker_color="#4F46E5"))
    st.plotly_chart(style(fig, 460))

    st.markdown("### Why this problem is hard")
    a, b, c = st.columns(3)
    with a:
        card("Similar classes", "Hate speech and offensive language look very similar, even to human annotators.")
    with b:
        card("No context", "TF-IDF looks at words only, so it cannot understand sarcasm or context.")
    with c:
        card("Little data", "Only 1,430 hate speech examples are available for learning.")

# ---------------- About ----------------
else:
    hero("ℹ️ About this project", "Goal, data, method and limitations.")
    a, b = st.columns(2)
    with a:
        card("Goal and dataset",
             "Automatically detect hate speech and offensive language in text.<br><br>"
             "<b>Dataset:</b> Davidson et al. (2017), 24,783 tweets labelled Hate Speech, Offensive or Neither.")
        st.write("")
        card("Method",
             "Text cleaning, TF-IDF (1 and 2 word phrases, 20,000 features), 80/20 stratified split, "
             "class weights.<br><br><b>Metrics:</b> Macro F1, per-class Precision and Recall, confusion matrix.")
    with b:
        card("Algorithms",
             "<b>Random Forest:</b> many decision trees vote.<br>"
             "<b>XGBoost:</b> trees built one after another, each fixing the previous mistakes.<br><br>"
             "<b>Tech stack:</b> Python, pandas, scikit-learn, XGBoost, Plotly, Streamlit, GitHub.")
        st.write("")
        card("Limitations",
             "The model reads words, not context, so sarcasm and quotes can fool it.<br>"
             "Only English tweets from 2017, so newer slang is not covered.<br>"
             "The dataset is known to flag some dialects unfairly, so a human should review flagged content.<br>"
             "This is a learning project, not a production moderation system.")
