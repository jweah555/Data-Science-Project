import os

import streamlit as st
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import anthropic


MODEL = "claude-opus-5-5"


def get_api_key():
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return os.environ.get("ANTHROPIC_API_KEY")


api_key = get_api_key()
if not api_key or "PASTE-YOUR-KEY" in api_key:
    st.error(
        "No Claude API key found. Add `ANTHROPIC_API_KEY = \"sk-ant-...\"` to "
        "`.streamlit/secrets.toml` in this folder, then refresh the page."
    )
    st.stop()

client = anthropic.Anthropic(api_key=api_key)


def ask_claude(prompt):
    """Send one prompt to Claude and return the text of its answer."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        # If Claude declines a request, retry it on a fallback model automatically.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "Claude declined to answer this request."
    return "".join(block.text for block in response.content if block.type == "text")


#----
#   Start of my actual report Page on StreamLit
#----
st.title("AI-assistant Data Science Report")

st.write("This is an example Data Science Report.")


SAMPLE_SIZE = 50_000
RANDOM_STATE = 42


@st.cache_data
def load_data(file):
    return pd.read_csv(file, low_memory=False)


@st.cache_data
def clean_data(df):
    """Keep one row per participant, then take a random sample of 50k.

    Returns the sample plus the row counts after each step, so the
    Data Cleaning section can show how the data was changed.
    """
    rows_before = len(df)

    # Step 1: one row per participant
    unique = df.drop_duplicates(subset="id")
    rows_after_dedup = len(unique)

    # Step 2: random 50k (or everything, if there are fewer than 50k people)
    n = min(SAMPLE_SIZE, rows_after_dedup)
    sample = unique.sample(n=n, random_state=RANDOM_STATE).reset_index(drop=True)

    return sample, rows_before, rows_after_dedup


# data/data.csv, located relative to this file (src/app/report.py -> project root)
DEFAULT_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "data.csv"
)

uploaded_file = st.file_uploader(
    "Upload your CSV dataset (data.csv is used if you don't upload one)",
    max_upload_size=150,
    type="csv",
)

if uploaded_file is not None:
    data = load_data(uploaded_file)
    source_name = uploaded_file.name
else:
    raw_data = load_data(DEFAULT_DATA_PATH)
    source_name = "data.csv"

    # -----------------------------------------------------------------------
    # Data Cleaning: sample 50k unique participants from data.csv
    # -----------------------------------------------------------------------
    st.header("Data Cleaning")

    data, rows_before, rows_after_dedup = clean_data(raw_data)

    st.write(f"**Original dataset:** `{source_name}` has **{rows_before:,}** rows "
             f"and **{raw_data.shape[1]}** columns.")

    st.subheader("Step 1: Keep one row per participant")
    st.code('unique = df.drop_duplicates(subset="id")', language="python")
    st.write(f"Removed **{rows_before - rows_after_dedup:,}** duplicate rows "
             f"(rows sharing an `id`). **{rows_after_dedup:,}** unique "
             f"participants remain.")

    st.subheader(f"Step 2: Randomly sample {SAMPLE_SIZE:,} participants")
    st.code(f"sample = unique.sample(n={SAMPLE_SIZE:_}, random_state={RANDOM_STATE})",
            language="python")
    st.write(f"Kept **{len(data):,}** of {rows_after_dedup:,} participants "
             f"({len(data) / rows_after_dedup:.1%}). `random_state={RANDOM_STATE}` "
             f"means the same sample is chosen every time the app runs.")

    st.subheader("Result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows before", f"{rows_before:,}")
    col2.metric("Rows after", f"{len(data):,}", delta=f"{len(data) - rows_before:,}")
    col3.metric("Unique ids", f"{data['id'].nunique():,}")

    if "speaker_cat" in data.columns:
        st.write("Check that the sample keeps the same mix of `speaker_cat` "
                 "as the full data:")
        mix = pd.DataFrame({
            "Full data (%)": raw_data["speaker_cat"].value_counts(normalize=True) * 100,
            "Sample (%)": data["speaker_cat"].value_counts(normalize=True) * 100,
        }).round(1)
        st.dataframe(mix)

    st.write("First rows of the cleaned sample:")
    st.dataframe(data.head())