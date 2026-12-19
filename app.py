import re
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Hate Speech Detection", page_icon="🛡️", layout="wide")

CLASSES = ["Hate Speech", "Offensive", "Neither"]
ICONS = {0: "🚨", 1: "⚠️", 2: "✅"}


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


def decide(probs, boost):
    adj = probs * np.array([boost, 1.0, 1.0])
    return adj.argmax(axis=1)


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
st.sidebar.title("🛡️ Hate Speech Detection")
page = st.sidebar.radio(
    "Go to",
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
    st.title("🛡️ Hate Speech and Offensive Language Detection")
    st.write("A machine learning system that reads a tweet or comment and classifies it as "
             "**Hate Speech**, **Offensive Language** or **Neither**.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tweets in dataset", "24,783")
    c2.metric("Classes", "3")
    c3.metric("Hate speech share", "5.8%")
    c4.metric("Model used", "XGBoost")

    st.subheader("How it works")
    st.markdown(
        """
1. The text is **cleaned** (links, usernames, symbols removed).
2. **TF-IDF** turns the words into numbers.
3. The **XGBoost** model gives a probability for each of the 3 classes.
4. The class with the highest probability is the prediction.
5. The **Check Text** page also shows *which words pushed the decision*.
        """
    )

    st.subheader("Algorithms used")
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
**🌲 Random Forest**
- Builds many decision trees, and all trees **vote**.
- Very high accuracy (0.887), but it missed most hate speech (Recall 0.129).
            """
        )
    with a2:
        st.markdown(
            """
**🚀 XGBoost (used in this app)**
- Builds trees **one after another**, each fixing the mistakes of the previous ones.
- Caught much more hate speech (Recall 0.577) and has the better Macro F1 (0.724).
            """
        )
    st.info("Use the menu on the left. Try **Check Text** first.")

# ---------------- Check Text ----------------
elif page == "🔍 Check Text":
    st.title("🔍 Check a Text")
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
                pred = int(decide(probs, boost)[0])
                p = probs[0]
                st.subheader(f"{ICONS[pred]} {CLASSES[pred]}")
                c1, c2, c3 = st.columns(3)
                for col, i in zip((c1, c2, c3), range(3)):
                    col.metric(CLASSES[i], f"{p[i] * 100:.1f}%")
                st.bar_chart(pd.Series(p, index=CLASSES))

                if pred == 0:
                    st.error("This text looks like hate speech. It should be flagged for review.")
                elif pred == 1:
                    st.warning("This text looks offensive, but not targeted hate speech.")
                else:
                    st.success("This text looks normal.")

                st.subheader("Which words pushed this decision?")
                try:
                    contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0][pred]
                    idx = X.indices
                    feats = pd.Series(contrib[idx], index=[names[i] for i in idx])
                    top = feats.reindex(feats.abs().sort_values(ascending=False).head(8).index)
                    st.bar_chart(top)
                    st.caption(f"Positive bar = pushes towards **{CLASSES[pred]}**. "
                               "Negative bar = pushes away from it.")
                except Exception:
                    st.caption("Word explanation is not available for this text.")

# ---------------- Batch Prediction ----------------
elif page == "📂 Batch Prediction":
    st.title("📂 Batch Prediction")
    st.write("Upload a CSV file with a column named **text**.")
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
            pred = decide(probs, boost)
            data["Prediction"] = [CLASSES[i] for i in pred]
            data["p_hate"] = probs[:, 0].round(3)
            data["p_offensive"] = probs[:, 1].round(3)
            data["p_neither"] = probs[:, 2].round(3)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Texts checked", len(data))
            c2.metric("Hate Speech", int((pred == 0).sum()))
            c3.metric("Offensive", int((pred == 1).sum()))
            c4.metric("Neither", int((pred == 2).sum()))
            st.dataframe(data, use_container_width=True)
            st.download_button("Download results", data.to_csv(index=False),
                               file_name="hate_speech_predictions.csv")
            st.caption("Only the first 5,000 rows are processed.")

# ---------------- Model Performance ----------------
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")

    st.subheader("Random Forest vs XGBoost (from notebook)")
    comp = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost"],
        "Accuracy": [0.887, 0.859],
        "Macro F1": [0.651, 0.724],
        "Hate Recall": [0.129, 0.577],
        "Hate Precision": [0.514, 0.315],
    })
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.caption("Random Forest has higher accuracy but misses most hate speech. "
               "XGBoost has better Macro F1 and Hate Recall, so it is used in this app.")

    st.subheader(f"XGBoost on the test set (hate sensitivity {boost:.1f})")
    cm, prec, rec, f1 = eval_scores(boost)
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{np.trace(cm) / cm.sum():.3f}")
    c2.metric("Macro F1", f"{f1.mean():.3f}")
    c3.metric("Hate Recall", f"{rec[0]:.3f}")

    per_class = pd.DataFrame({"Precision": prec.round(3), "Recall": rec.round(3), "F1": f1.round(3)},
                             index=CLASSES)
    st.dataframe(per_class, use_container_width=True)

    st.write("**Confusion matrix** (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(cm, index=[f"Actual {c}" for c in CLASSES],
                              columns=[f"Pred {c}" for c in CLASSES]),
                 use_container_width=True)

    st.subheader("Effect of hate sensitivity")
    rows = []
    for b in np.arange(0.5, 4.01, 0.25):
        _, pr, rc, ff = eval_scores(b)
        rows.append({"Sensitivity": round(float(b), 2), "Hate Precision": pr[0],
                     "Hate Recall": rc[0], "Macro F1": ff.mean()})
    st.line_chart(pd.DataFrame(rows).set_index("Sensitivity"))
    st.caption("When sensitivity goes up, Hate Recall goes up but Hate Precision comes down. "
               "A platform chooses the balance.")

# ---------------- Data Insights ----------------
elif page == "📈 Data Insights":
    st.title("📈 Data Insights")

    st.subheader("1. Class imbalance")
    st.bar_chart(pd.Series({"Hate Speech": 1430, "Offensive": 19190, "Neither": 4163}))
    st.warning(
        "Hate speech is only 5.8% of the data, and 77% of tweets are Offensive. "
        "A model that always says 'Offensive' would get about 77% accuracy and catch no hate speech. "
        "That is why Macro F1 and per-class Recall are used, not accuracy."
    )

    st.subheader("2. Most important words for the model")
    st.caption("These words come from real tweets and can be offensive.")
    gain = booster.get_score(importance_type="gain")
    imp = pd.Series({names[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False).head(15)
    st.bar_chart(imp)

    st.subheader("3. Why this problem is hard")
    st.markdown(
        """
- Hate speech and offensive language look very similar, even to human annotators.
- TF-IDF looks at words only, so it cannot understand sarcasm or context.
- Only 1,430 hate speech examples are available for learning.
        """
    )

# ---------------- About ----------------
else:
    st.title("ℹ️ About this project")
    st.markdown(
        """
**Goal:** automatically detect hate speech and offensive language in text.

**Dataset:** Davidson et al. (2017), 24,783 tweets labelled Hate Speech, Offensive or Neither.

**Steps:** text cleaning, TF-IDF (1 and 2 word phrases, 20,000 features), 80/20 stratified split, class weights.

**Algorithms**
- **Random Forest:** many decision trees vote.
- **XGBoost:** trees built one after another, each fixing the previous mistakes.

**Metrics:** Macro F1, per-class Precision and Recall, confusion matrix. Accuracy alone is misleading here.

**Tech stack:** Python, pandas, scikit-learn, XGBoost, Streamlit, GitHub.

**Limitations**
- The model reads words, not context, so sarcasm and quotes can fool it.
- Only English tweets from 2017, so newer slang is not covered.
- The dataset is known to flag some dialects unfairly, so a human should always review flagged content.
- This is a learning project, not a production moderation system.
        """
    )
