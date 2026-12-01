import base64
import io
import json
import os

import streamlit as st
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from pydantic import BaseModel, Field

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from helpers import prepare_for_model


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

# ---------------------------------------------------------------------------
# LLM: Claude through LangChain (ChatAnthropic) + the Anthropic API.
# Every AI call in this app goes through ask_claude(), which uses llm.invoke().
# ---------------------------------------------------------------------------
llm = ChatAnthropic(
    model=MODEL,
    api_key=api_key,
    max_tokens=16000,
    effort="medium",
    # If Claude declines a request, retry it on a fallback model automatically.
    betas=["server-side-fallback-2026-07-01"],
    model_kwargs={"fallbacks": "default"},
)


def ask_claude(prompt):
    """Send one prompt to Claude through LangChain and return the text of its answer."""
    response = llm.invoke(prompt)
    if response.response_metadata.get("stop_reason") == "refusal":
        return "Claude declined to answer this request."
    return str(response.text)


def ask_claude_many(prompts):
    """Send several prompts to Claude through LangChain at once (llm.batch)."""
    responses = llm.batch(prompts, config={"max_concurrency": 3})
    return ["Claude declined to answer this request."
            if r.response_metadata.get("stop_reason") == "refusal" else str(r.text)
            for r in responses]


def figure_to_image(fig):
    """Turn a matplotlib figure into a base64 PNG that LangChain can send to Claude."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80, bbox_inches="tight")
    return {"type": "image", "base64": base64.b64encode(buffer.getvalue()).decode(),
            "mime_type": "image/png"}


#----
#   Start of my actual report Page on StreamLit
#----
st.title("AI-assistant Data Science Report")

st.write("This report cleans a 50,000-participant sample of a large online "
         "English grammar quiz, showing each step, what it changes and why.")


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


# Columns that carry no information in the sample:
# "Unnamed: 0" is the leftover R row number; the other three are 0 for everyone.
DROP_COLUMNS = ["Unnamed: 0", "dyslexia", "dictionary", "already_participated"]


@st.cache_data
def tidy_columns(df):
    """Drop unused columns and store id as a whole number."""
    s = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # Convert id from decimal (174757.0) to whole number
    if s["id"].isna().any():
        raise ValueError("Some rows have no id, so id cannot be made an integer.")
    s["id"] = s["id"].astype(int)
    if not s["id"].is_unique:
        raise ValueError("id is not unique after sampling.")

    return s


# ---------------------------------------------------------------------------
# Education: the same level is written many ways (two English wordings,
# translated answers, and text with broken characters). Map them all onto
# six short, ordered levels.
# ---------------------------------------------------------------------------
education_map = {
    "Didn't Finish High School (less than 13 years ed)": "Less than HS",
    "Haven't Finished High School (less than 13 years ed)": "Less than HS",
    "High School Degree (12-13 years)": "High school",
    "Some Undergrad (higher ed)": "Some college",
    "Undergraduate Degree (3-5 years higher ed)": "Bachelor's",
    "Some Graduate School": "Some grad school",
    "Graduate Degree": "Graduate degree",
}

# Keywords for answers in other languages. Order matters: "Lisans Derecesi"
# (Bachelor's) is matched before plain "Lisans" (Yüksek Lisans = Master's).
foreign_education = {
    "videreg|Não completaram": "Less than HS",
    "High School Degree|grau completo": "High school",
    "Lisans Derecesi|Egyetemi": "Bachelor's",
    "Doktori|Graduate School": "Some grad school",
    "Undergrad|старшекурсник|niversite|æœ¬ç§‘": "Some college",
    "Lisans": "Graduate degree",
}

education_order = ["Less than HS", "High school", "Some college",
                   "Bachelor's", "Some grad school", "Graduate degree"]


@st.cache_data
def normalize_education(df):
    """Map every education answer onto one of six ordered levels."""
    s = df.copy()
    s["education"] = s["education"].replace(education_map)

    for keyword, level in foreign_education.items():
        not_mapped = ~s["education"].isin(education_map.values())
        s.loc[not_mapped & s["education"].str.contains(keyword, na=False),
              "education"] = level

    # Answers that match no level become blank (Step 5 warns how many)
    s.loc[~s["education"].isin(education_order), "education"] = None
    s["education"] = pd.Categorical(s["education"], categories=education_order,
                                    ordered=True)
    return s


# ---------------------------------------------------------------------------
# Yes/no columns: store as whole numbers 0 / 1 instead of 0.0 / 1.0 or text
# ---------------------------------------------------------------------------
YES_NO_COLUMNS = ["house_Eng", "Ebonics"]


@st.cache_data
def normalize_yes_no(df):
    """Store yes/no columns as whole numbers (Int64), keeping blanks as <NA>."""
    s = df.copy()
    # pd.to_numeric handles Ebonics, which is stored as text ("0" / "1").
    # errors="coerce" turns anything that isn't a number (e.g. "Array") blank.
    s[YES_NO_COLUMNS] = (s[YES_NO_COLUMNS].apply(pd.to_numeric, errors="coerce")
                         .astype("Int64"))
    return s


# ---------------------------------------------------------------------------
# Question columns: q1, q2, ... q35_8 hold 1 (right) or 0 (wrong) for each
# test question. "correct" already stores the share answered right, so the
# individual questions are dropped for analysis.
# ---------------------------------------------------------------------------
Q_COLUMN_PATTERN = r"^q\d"


@st.cache_data
def drop_question_columns(df):
    """Drop the per-question columns, keeping the summary score columns."""
    q_columns = df.filter(regex=Q_COLUMN_PATTERN).columns
    return df.drop(columns=q_columns)


# ---------------------------------------------------------------------------
# Remove columns: "tests" only records which quiz page was taken
# ---------------------------------------------------------------------------
@st.cache_data
def drop_tests_column(df):
    return df.drop(columns=["tests"])


# ---------------------------------------------------------------------------
# Missing values: record who was asked the immersion questions (before any
# fillna), then fill blanks in Eng_little
# ---------------------------------------------------------------------------
@st.cache_data
def add_asked_immersion(df):
    s = df.copy()
    s["asked_immersion"] = s["Eng_country_yrs"].notna().astype(int)
    return s


SOME_IMMERSION_RANGE = (0.1, 0.9)


@st.cache_data
def fill_eng_little(df):
    """Label blank Eng_little as "some" when immersion is 10-90%, else "unclassified"."""
    s = df.copy()
    middle = s["Eng_little"].isna() & s["Lived_Eng_per"].between(*SOME_IMMERSION_RANGE)
    s.loc[middle, "Eng_little"] = "some"
    s["Eng_little"] = s["Eng_little"].fillna("unclassified")
    return s


# ---------------------------------------------------------------------------
# Wrong formats: combine date + time text into one real datetime column
# ---------------------------------------------------------------------------
DATETIME_FORMAT = "%m/%d/%y %H:%M:%S"


@st.cache_data
def combine_datetime(df):
    s = df.copy()
    s["datetime"] = pd.to_datetime(s["date"] + " " + s["time"], format=DATETIME_FORMAT)
    return s.drop(columns=["date", "time"])


# ---------------------------------------------------------------------------
# Normalize countries (runs before rare countries are grouped, so that
# misspelled names are fixed first instead of being lumped into "Other")
# ---------------------------------------------------------------------------
country_map = {
    "The Netherlands": "Netherlands",
    "The Philippines": "Philippines",
    "Korea-South": "South Korea",
    "Burma (Myanmar)": "Myanmar",
    "Democratic Republic": "Congo",
    "Arjantin": "Argentina",
    "Brasil": "Brazil",
    "Norge": "Norway",
    "Magyarország": "Hungary",
    "Россия": "Russia",
    "Côte d'Ivoire": "Ivory Coast",
}
garbled_country_map = {
    "TÃ¼rkiye": "Turkey",
    "FinnorszÃ¡g": "Finland",
    "OlaszorszÃ¡g": "Italy",
    "EgyesÃ¼lt": "United Kingdom",
    "KÄ±brÄ±s": "Cyprus",
    "CÃ´te": "Ivory Coast",
    "SÃ£o Tom": "Sao Tome & Principe",
    "^Ð": "Russia",
    "^å": "Taiwan",
}
junk = ["1", "The"]

MAX_COUNTRIES = 3
COUNTRY_COLUMNS = [f"country_{i}" for i in range(1, MAX_COUNTRIES + 1)]


def split_country_list(df, column):
    """Split a comma-separated country list into one row per country."""
    return df[column].str.strip(" ,").str.split(r"\s*,\s*", regex=True).explode()


def normalize_countries(df, column):
    """Split a country list, fix variant/translated/garbled names, drop junk, and remove repeats."""
    countries = split_country_list(df, column)
    countries = countries.replace(country_map)
    for keyword, name in garbled_country_map.items():
        countries[countries.str.contains(keyword, na=False)] = name
    countries = countries[~countries.isin(junk)]
    return (countries.groupby(level=0).agg(lambda x: sorted(set(x.dropna())))
            .reindex(df.index, fill_value=[]))


@st.cache_data
def normalize_country_columns(df):
    s = df.copy()

    # Current country: capped at 1 (first country listed)
    current = normalize_countries(s, "currcountry")
    s["currcountry"] = current.apply(lambda x: x[0] if len(x) > 0 else None)

    # Countries lived in: capped at 3 columns, which replace "countries"
    lived = normalize_countries(s, "countries")
    country_cols = pd.DataFrame(lived.str[:MAX_COUNTRIES].tolist(), index=lived.index)
    country_cols = country_cols.reindex(columns=range(MAX_COUNTRIES))
    country_cols.columns = COUNTRY_COLUMNS

    columns = list(s.columns)
    position = columns.index("countries")
    new_order = columns[:position] + COUNTRY_COLUMNS + columns[position + 1:]
    s = pd.concat([s, country_cols], axis=1)[new_order]

    s = s.copy()
    s["countries_count"] = lived.str.len()
    return s


# ---------------------------------------------------------------------------
# Group rare categories: countries with fewer than 30 people become "Other"
# ---------------------------------------------------------------------------
RARE_COUNTRY_LIMIT = 30


@st.cache_data
def group_rare_countries(df):
    s = df.copy()
    country_counts = s["currcountry"].value_counts()
    rare_countries = country_counts[country_counts < RARE_COUNTRY_LIMIT].index
    s["currcountry"] = s["currcountry"].replace(list(rare_countries), "Other")
    return s


# ---------------------------------------------------------------------------
# Normalize regions: four country-specific region columns become region_1 and
# region_2, and the UK postcode column (UK_constituency) is dropped
# ---------------------------------------------------------------------------
region_columns = ["US_region", "UK_region", "Can_region", "Ir_region"]
region_map = {
    "District of Columnbia": "Washington DC",
    "South Tiperary": "South Tipperary",
}
region_junk = ["none", "1"]

MAX_REGIONS = 2
REGION_COLUMNS = [f"region_{i}" for i in range(1, MAX_REGIONS + 1)]


def split_region_lists(df):
    """Split every region column at the commas and stack them, one row per region."""
    return pd.concat(
        [df[c].str.strip(" ,").str.split(r"\s*,\s*", regex=True).explode()
         for c in region_columns]
    )


def collect_regions(df):
    """One sorted list of cleaned regions per participant, from all four columns."""
    regions = split_region_lists(df)
    regions = regions.str.split("/").str[0]  # "Dublin/Ath Cliath" -> "Dublin"
    regions = regions.replace(region_map)
    regions = regions[~regions.isin(region_junk)]
    return (regions.groupby(level=0).agg(lambda x: sorted(set(x.dropna())))
            .reindex(df.index, fill_value=[]))


@st.cache_data
def normalize_regions(df):
    s = df.copy()
    regions = collect_regions(s)

    region_cols = pd.DataFrame(regions.str[:MAX_REGIONS].tolist(), index=regions.index)
    region_cols = region_cols.reindex(columns=range(MAX_REGIONS))
    region_cols.columns = REGION_COLUMNS

    columns = list(s.columns)
    position = columns.index("US_region")
    remove = region_columns + ["UK_constituency"]
    new_order = (columns[:position] + REGION_COLUMNS
                 + [c for c in columns[position:] if c not in remove])
    s = pd.concat([s, region_cols], axis=1)[new_order]

    s = s.copy()
    s["regions_count"] = regions.str.len()
    return s


# ---------------------------------------------------------------------------
# Normalize type: the researchers' answer-key group for each participant.
# Chinese names are shortened to match the language columns, and blanks
# (participants who did not fit one clean group) are labeled "unassigned".
# ---------------------------------------------------------------------------
type_map = {
    "Mandarin (Chinese)": "Mandarin",
    "Taiwanese/Min Nan (Chinese)": "Hokkien",
    "Hokkien (Chinese)": "Hokkien",
    "Cantonese/Yue (Chinese)": "Cantonese",
    "Shanghainese/Wu (Chinese)": "Wu",
}


@st.cache_data
def normalize_type(df):
    s = df.copy()
    s["type"] = s["type"].replace(type_map)
    s["type"] = s["type"].fillna("unassigned")
    return s


# ---------------------------------------------------------------------------
# Fix Lived_Eng_per: it is a share of time (0 to 1).
#  - The original researchers' script (processing.R) blanked every value
#    above 1.1, so some participants who WERE asked have a blank share.
#    Recalculate it for them from Eng_country_yrs / (age - Eng_start).
#  - People who started learning this year (age == Eng_start) have 0 years
#    to divide by: 1.0 if they lived in an English-speaking country, else 0.
#  - Cap every value at 1.0. Values above 1 come from people reporting more
#    years in an English-speaking country than years since they started learning.
# ---------------------------------------------------------------------------
LIVED_ENG_PER_CAP = 1.0


def lived_share_to_recalculate(df):
    """True for asked participants whose share is blank but can be recalculated."""
    return (df["asked_immersion"].eq(1) & df["Lived_Eng_per"].isna()
            & df["Eng_country_yrs"].notna())


LOT_SHARE = 0.9  # processing.R: "lot" = Lived_Eng_per > 0.9 and Eng_start > 0


def now_lot(df, recalculated):
    """Recalculated rows that meet the "lot" rule and are still unclassified."""
    return (recalculated & (df["Lived_Eng_per"] > LOT_SHARE) & (df["Eng_start"] > 0)
            & df["Eng_little"].eq("unclassified"))


@st.cache_data
def fix_lived_eng_per(df):
    s = df.copy()
    blank = lived_share_to_recalculate(s)
    years_learning = s["age"] - s["Eng_start"]
    share = (s["Eng_country_yrs"] / years_learning.where(years_learning > 0)).where(
        years_learning > 0, (s["Eng_country_yrs"] > 0).astype(float))
    s.loc[blank, "Lived_Eng_per"] = share[blank]
    s["Lived_Eng_per"] = s["Lived_Eng_per"].clip(upper=LIVED_ENG_PER_CAP)

    # Their Eng_little was "unclassified" only because the share was blank.
    # Apply the researchers' own "lot" rule (over 90% of learning time
    # immersed, learner) to the recalculated shares.
    s.loc[now_lot(s, blank), "Eng_little"] = "lot"
    return s


# ---------------------------------------------------------------------------
# Group rare languages and regions: values shared by fewer than 30 people
# become "Other", counted across each group of columns together
# ---------------------------------------------------------------------------
RARE_VALUE_LIMIT = 30
RARE_GROUPS = {
    "Native languages": ["language_1", "language_2", "language_3", "language_4"],
    "Primary languages": ["prime_language_1", "prime_language_2",
                          "prime_language_3", "prime_language_4"],
    "Regions": ["region_1", "region_2"],
}


def group_rare(df, columns, cutoff=RARE_VALUE_LIMIT):
    """Replace values shared by fewer than `cutoff` people with "Other" and remove repeated "Other"."""
    values = df[columns].stack().dropna()  # pandas 3 stack() keeps blanks
    counts = values.value_counts()
    rare = counts[counts < cutoff].index
    values = values.replace(list(rare), "Other")
    values = values.groupby(level=0).agg(lambda x: list(dict.fromkeys(x)))
    grouped = pd.DataFrame(values.tolist(), index=values.index).reindex(df.index)
    grouped.columns = columns[:grouped.shape[1]]
    for col in columns:
        df[col] = grouped[col] if col in grouped.columns else None


@st.cache_data
def group_rare_languages_regions(df):
    s = df.copy()
    for columns in RARE_GROUPS.values():
        group_rare(s, columns)
    return s.copy()


# ---------------------------------------------------------------------------
# Normalize languages
# ---------------------------------------------------------------------------
language_map = {
    "Magyar": "Hungarian",
    "Olasz": "Italian",
    "Orosz": "Russian",
    "Arnavutluk": "Albanian",
    "Norsk": "Norwegian",
    "Inglês": "English",
    "Espanhol": "Spanish",
    "Japonês": "Japanese",
    "Português": "Portuguese",
    "Русский": "Russian",
}
garbled_map = {
    "TÃ¼rk": "Turkish",
    "DiÄŸer": "Other",
    "^Ð": "Russian",
    "é–©": "Chinese/Taiwanese/Min Nan/Hokkien",
    "å»£": "Chinese/Cantonese/Yue",
    "^ä¸": "Chinese/Mandarin",
}
chinese_map = {
    "Chinese/Cantonese/Yue": "Cantonese",
    "Chinese/Yue": "Cantonese",
    "Chinese/Taiwanese/Min Nan/Hokkien": "Hokkien",
    "Chinese/Hokkien": "Hokkien",
    "Chinese/Mandarin": "Mandarin",
    "Chinese/Wu/Shanghainese": "Wu",
    "Chinese/Xiang/Hunanese": "Xiang",
    "Chinese/Hakka": "Hakka",
    "Chinese/Gan": "Gan",
    "Chinese/Min Bei": "Min Bei",
    "Chinese/Min Zhong": "Min Zhong",
    "Chinese/Pu Xian": "Pu Xian",
    "Chinese/Shaozhou Tuhua": "Shaozhou Tuhua",
    "Chinese/Danzhou": "Danzhou",
    "Chinese/Xianghua": "Xianghua",
}

MAX_LANGUAGES = 4
LANGUAGE_COLUMNS = {
    "natlangs": [f"language_{i}" for i in range(1, MAX_LANGUAGES + 1)],
    "primelangs": [f"prime_language_{i}" for i in range(1, MAX_LANGUAGES + 1)],
}


def normalize_languages(df, column):
    """Split a language list, fix translated/garbled names, and remove repeats."""
    languages = df[column].str.strip(" ,").str.split(r"\s*,\s*", regex=True).explode()
    languages = languages.replace(language_map)
    for keyword, name in garbled_map.items():
        languages[languages.str.contains(keyword, na=False)] = name
    languages = languages.replace(chinese_map)
    return languages.groupby(level=0).agg(lambda x: sorted(set(x.dropna())))


@st.cache_data
def split_languages(df):
    """Add up to 4 language columns and a language count for natlangs and primelangs."""
    s = df.copy()
    new_columns = []
    counts = {}
    for column, names in LANGUAGE_COLUMNS.items():
        langs = normalize_languages(s, column)
        # One column per language; rows with fewer than 4 are filled with blanks
        cols = pd.DataFrame(langs.str[:MAX_LANGUAGES].tolist(), index=langs.index)
        cols = cols.reindex(columns=range(MAX_LANGUAGES))
        cols.columns = names
        new_columns.append(cols)
        counts[f"{column}_count"] = langs.str.len()
    s = pd.concat([s, *new_columns], axis=1)
    for name, count in counts.items():
        s[name] = count
    # The original text lists are now redundant with the new columns
    s = s.drop(columns=list(LANGUAGE_COLUMNS))
    return s.copy()


# ---------------------------------------------------------------------------
# Missing values: label blank country and first languages "Unknown".
# Immersion blanks (Eng_country_yrs, Lived_Eng_per, house_Eng) mean "not
# asked" and stay blank; models fill them in helpers.prepare_for_model().
# ---------------------------------------------------------------------------
unknown_cols = ["currcountry", "language_1", "prime_language_1"]


@st.cache_data
def fill_unknown(df):
    s = df.copy()
    s[unknown_cols] = s[unknown_cols].fillna("Unknown")
    return s


# ---------------------------------------------------------------------------
# Save clean data
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
ANALYSIS_PATH = os.path.join(DATA_DIR, "sample_50k_analysis.csv")


@st.cache_data
def save_clean_data(df, path):
    df.to_csv(path, index=False)
    return os.path.normpath(path)


# data/data.csv, located relative to this file (src/app/report.py -> project root)
DEFAULT_DATA_PATH = os.path.join(DATA_DIR, "data.csv")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset (data.csv is used if you don't upload one)",
    max_upload_size=150,
    type="csv",
)

# Columns the cleaning steps read. An uploaded file must have all of them
# (the q1, q2, ... question columns are also needed, for Step 7).
REQUIRED_COLUMNS = [
    "id", "date", "time", "education", "tests", "Eng_start", "Eng_country_yrs",
    "house_Eng", "Ebonics", "countries", "currcountry", "natlangs", "primelangs",
    *region_columns, "UK_constituency", "speaker_cat", "type", "Lived_Eng_per",
    "Eng_little", "correct", "elogit", "age",
]


def missing_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if df.filter(regex=Q_COLUMN_PATTERN).empty:
        missing.append("q1, q2, ... (question columns)")
    return missing


def show_data_cleaning(raw_data, source_name, save_path):
    """Run every cleaning step on raw_data and explain each one on the page.

    save_path is where the cleaned CSV is written, or None to offer it as a
    download instead (used for uploaded files, so data.csv's saved results
    are never overwritten).
    """
    # -----------------------------------------------------------------------
    # Data Cleaning: sample 50k unique participants
    # -----------------------------------------------------------------------
    st.header("Data Cleaning")

    sampled, rows_before, rows_after_dedup = clean_data(raw_data)
    tidied = tidy_columns(sampled)
    educated = normalize_education(tidied)
    yes_no_fixed = normalize_yes_no(educated)
    no_questions = drop_question_columns(yes_no_fixed)
    no_tests = drop_tests_column(no_questions)
    immersion_flagged = add_asked_immersion(no_tests)
    eng_filled = fill_eng_little(immersion_flagged)
    dated = combine_datetime(eng_filled)
    countries_fixed = normalize_country_columns(dated)
    countries_grouped = group_rare_countries(countries_fixed)
    languages_split = split_languages(countries_grouped)
    regions_fixed = normalize_regions(languages_split)
    type_fixed = normalize_type(regions_fixed)
    lived_capped = fix_lived_eng_per(type_fixed)
    rare_grouped = group_rare_languages_regions(lived_capped)
    data = fill_unknown(rare_grouped)

    st.subheader("Purpose")
    st.markdown(
        f"""
**The original data** (`{source_name}`) has **{rows_before:,} rows** and
**{raw_data.shape[1]} columns**. It is too large to explore quickly, a few
participants appear more than once, and some columns carry no information:
a leftover row-number column from R, and flags that are 0 for every participant.
The `id` column is also stored as a decimal (for example `174757.0`).

**The cleaned data** keeps **{len(data):,} unique participants** and
**{data.shape[1]} columns**. Each step below says what it changes and why.
"""
    )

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

    st.subheader("Step 3: Drop columns that carry no information")
    st.code(f"s = s.drop(columns={DROP_COLUMNS})", language="python")
    dropped = pd.DataFrame({
        "Column": DROP_COLUMNS,
        "Why it was dropped": [
            "Leftover row numbers from R, not real data",
            *[f"Value is {sampled[c].unique()[0]} for all {len(sampled):,} participants"
              if sampled[c].nunique() == 1 else "Has more than one value"
              for c in DROP_COLUMNS[1:]],
        ],
    })
    st.dataframe(dropped, hide_index=True)
    st.write(f"Columns went from **{sampled.shape[1]}** to **{tidied.shape[1]}**.")

    st.subheader("Step 4: Store id as a whole number")
    st.code('s["id"] = s["id"].astype(int)', language="python")
    st.write(f"`id` was stored as a decimal (`{sampled['id'].dtype}`, e.g. "
             f"`{sampled['id'].iloc[0]}`) and is now a whole number "
             f"(`{tidied['id'].dtype}`, e.g. `{tidied['id'].iloc[0]}`). Checked first: "
             f"no ids are missing, and every id is still unique.")

    st.subheader("Step 5: Normalize the education column")
    st.write(
        f"`education` had **{tidied['education'].nunique()}** different answers for "
        f"what are really **{len(education_order)}** levels. The same level was "
        "written two ways in English (\"Didn't Finish\" and \"Haven't Finished\" High "
        "School), some answers were in other languages (Turkish, Hungarian, Russian, "
        "Portuguese, Norwegian, Chinese), and some had broken characters from a text "
        "encoding error (for example `YÃ¼ksek Lisans`)."
    )
    st.code(
        'df["education"] = df["education"].replace(education_map)\n'
        "\n"
        "for keyword, level in foreign_education.items():\n"
        '    not_mapped = ~df["education"].isin(education_map.values())\n'
        '    df.loc[not_mapped & df["education"].str.contains(keyword, na=False),\n'
        '           "education"] = level\n'
        "\n"
        'df["education"] = pd.Categorical(df["education"],\n'
        "                                 categories=education_order, ordered=True)",
        language="python",
    )
    st.markdown(
        "1. **Exact matches:** the 7 English answers are renamed with `education_map`.\n"
        "2. **Keyword matches:** any answer still not mapped is matched by a keyword "
        "from `foreign_education`, such as `Lisans Derecesi` (Turkish for Bachelor's) "
        "or `Egyetemi` (Hungarian for university).\n"
        "3. **Ordered category:** the six levels are put in order from *Less than HS* "
        "to *Graduate degree*, so sorting and charts follow education level, not "
        "the alphabet."
    )

    st.write("Every original answer and the level it was mapped to:")
    mapping = (
        pd.DataFrame({"Original answer": tidied["education"],
                      "New level": educated["education"]})
        .value_counts(dropna=False)
        .rename("Participants")
        .reset_index()
        .query("Participants > 0")  # drop pairings that never happen (category columns list every level)
        .sort_values(["New level", "Participants"], ascending=[True, False])
    )
    st.dataframe(mapping, hide_index=True)

    unmapped = int(educated["education"].isna().sum() - tidied["education"].isna().sum())
    if unmapped:
        st.warning(f"{unmapped:,} answers did not match any level and are now blank.")
    else:
        st.write("Every answer matched a level; no answers were lost.")

    st.write("Participants per education level after normalizing:")
    st.dataframe(educated["education"].value_counts(sort=False).rename("Participants"))

    st.subheader("Step 6: Store house_Eng and Ebonics as whole numbers")
    st.write(
        "`house_Eng` and `Ebonics` are yes/no answers (1 = yes, 0 = no), but they "
        "were not stored as whole numbers: `house_Eng` used decimals (`0.0` / `1.0`) "
        "and `Ebonics` was stored as text (`\"0\"` / `\"1\"`). Both are converted to "
        "whole numbers. `Int64` (capital I) is used because it allows blanks, "
        "which are kept as `<NA>` for participants who were not asked."
    )
    st.code(
        'df[["house_Eng", "Ebonics"]] = (\n'
        '    df[["house_Eng", "Ebonics"]]\n'
        '    .apply(pd.to_numeric, errors="coerce").astype("Int64")\n'
        ")",
        language="python",
    )

    def sort_key(v):
        try:
            return (0, float(v), "")
        except (TypeError, ValueError):
            return (1, 0.0, str(v))  # text such as "Array" goes last

    def describe_values(col):
        values = sorted(col.dropna().unique(), key=sort_key)
        shown = " / ".join(f'"{v}"' if isinstance(v, str) else str(v) for v in values)
        return f"{shown} ({col.dtype})"

    not_numbers = {
        c: int((educated[c].notna()
                & pd.to_numeric(educated[c], errors="coerce").isna()).sum())
        for c in YES_NO_COLUMNS
    }
    if any(not_numbers.values()):
        st.warning(
            "Some values were not 0 or 1 and are now blank: "
            + ", ".join(f"`{c}` {n:,}" for c, n in not_numbers.items() if n)
            + ". `errors=\"coerce\"` turns anything that is not a number (such as "
            "the text `Array`, from a form error) into a blank."
        )

    yes_no = pd.DataFrame({
        "Column": YES_NO_COLUMNS,
        "Before": [describe_values(educated[c]) for c in YES_NO_COLUMNS],
        "After": [describe_values(yes_no_fixed[c]) for c in YES_NO_COLUMNS],
        "Blank (<NA>)": [f"{yes_no_fixed[c].isna().sum():,}" for c in YES_NO_COLUMNS],
    })
    st.dataframe(yes_no, hide_index=True)

    st.subheader("Step 7: Drop the individual question columns")
    q_columns = yes_no_fixed.filter(regex=Q_COLUMN_PATTERN).columns
    st.write(
        f"The data has **{len(q_columns)}** question columns (`{q_columns[0]}`, "
        f"`{q_columns[1]}`, ... `{q_columns[-1]}`), one per test question, each "
        "holding 1 if the participant got it right and 0 if not. The `correct` "
        "column already summarizes them: it is the number of right answers "
        f"divided by {len(q_columns)}. The analysis uses the overall score, not "
        "single questions, so these columns are dropped."
    )
    st.code(
        'q_columns = df.filter(regex=r"^q\\d").columns\n'
        "analysis_df = df.drop(columns=q_columns)",
        language="python",
    )

    # Check that "correct" really is the total of the question columns
    q_share = yes_no_fixed[q_columns].sum(axis=1) / len(q_columns)
    matches = int((q_share - yes_no_fixed["correct"]).abs().lt(1e-6).sum())
    if matches == len(yes_no_fixed):
        st.write(f"Checked before dropping: for all **{matches:,}** participants, "
                 f"`correct` equals (right answers ÷ {len(q_columns)}), so no "
                 "information is lost.")
    else:
        st.warning(f"`correct` matches the question total for only {matches:,} of "
                   f"{len(yes_no_fixed):,} participants; check before relying on it.")

    example = yes_no_fixed.iloc[1]
    st.write(f"Example: participant `{example['id']}` got "
             f"**{int(example[q_columns].sum())}** of {len(q_columns)} right, and "
             f"their `correct` is **{example['correct']:.4f}** "
             f"({int(example[q_columns].sum())} ÷ {len(q_columns)}).")
    st.write(f"Columns went from **{yes_no_fixed.shape[1]}** to "
             f"**{no_questions.shape[1]}**. Remaining columns: "
             f"{', '.join(f'`{c}`' for c in no_questions.columns)}.")

    # --- Step 8: tests column ---------------------------------------------
    st.subheader("Step 8: Drop the tests column")
    tests_values = no_questions["tests"].value_counts()
    st.write(
        "`tests` records which quiz pages a participant was shown, not anything "
        f"about the participant. It has only **{len(tests_values)}** values, and "
        f"**{tests_values.iloc[0]:,}** of {len(no_questions):,} participants "
        f"({tests_values.iloc[0] / len(no_questions):.1%}) have the same one "
        f"(`{tests_values.index[0]}`), so it is dropped."
    )
    st.code('df = df.drop(columns=["tests"])', language="python")
    st.dataframe(tests_values.rename("Participants"))

    # --- Step 9a: asked_immersion ------------------------------------------
    st.subheader("Step 9a: Record who was asked about immersion")
    asked = immersion_flagged["asked_immersion"]
    st.write(
        "`Eng_country_yrs`, `Lived_Eng_per` and `house_Eng` are blank for "
        "participants who were **not asked** the immersion questions. Those blanks "
        "stay blank in the saved data, but models fill them with 0 (see Step 18), "
        "and then a model could not tell \"not asked\" apart from a real answer of "
        "0. A new column, `asked_immersion`, records the difference: **1** if the "
        "participant was asked (`Eng_country_yrs` has a value), **0** if not. It is "
        "created first, before any blank is filled, so it reflects the original "
        "answers."
    )
    st.code('df["asked_immersion"] = df["Eng_country_yrs"].notna().astype(int)',
            language="python")
    st.dataframe(asked.value_counts().sort_index()
                 .rename(index={1: "1 (asked)", 0: "0 (not asked)"})
                 .rename("Participants"))
    lived_mismatch = int(((asked == 1) & immersion_flagged["Lived_Eng_per"].isna()).sum())
    st.caption(
        "Any model that uses the immersion columns should include `asked_immersion` "
        f"as an input too. Note: {lived_mismatch:,} participants were asked but "
        "still have a blank `Lived_Eng_per` (Step 16 recalculates it), so "
        "`asked_immersion` follows `Eng_country_yrs`, not `Lived_Eng_per`."
    )

    # --- Step 9b: Eng_little missing values -------------------------------
    st.subheader("Step 9b: Fill blanks in Eng_little")
    lo, hi = SOME_IMMERSION_RANGE
    blank = no_tests["Eng_little"].isna()
    middle = blank & no_tests["Lived_Eng_per"].between(lo, hi)
    st.write(
        f"`Eng_little` groups participants by how much English immersion they "
        f"had, but **{blank.sum():,}** of them are blank. They are filled in two "
        "steps, so that only people we can justify get the new \"some\" label."
    )
    st.code(
        'middle = df["Eng_little"].isna() & df["Lived_Eng_per"].between(0.1, 0.9)\n'
        'df.loc[middle, "Eng_little"] = "some"\n'
        'df["Eng_little"] = df["Eng_little"].fillna("unclassified")',
        language="python",
    )
    st.markdown(
        f"""
1. **Find the middle group.** `middle` marks each row True or False by checking
   two conditions, and `&` means both must be true:
   - `df["Eng_little"].isna()`: is `Eng_little` blank?
   - `df["Lived_Eng_per"].between({lo}, {hi})`: did they spend {lo:.0%}–{hi:.0%}
     of their English-learning time in an English-speaking country?

   **{middle.sum():,}** rows are True. `middle` is only a list of True/False
   values; it is not saved in the data.
2. **Label them "some".** `df.loc[rows, column]` means "in these rows, in this
   column", so "some" goes into `Eng_little` only where `middle` is True.
3. **Label everyone still blank "unclassified".** These **{blank.sum() - middle.sum():,}**
   participants have no immersion value, or fall outside the 10–90% range, so we
   can't honestly call them "some".
"""
    )
    eng_compare = pd.DataFrame({
        "Before": no_tests["Eng_little"].value_counts(dropna=False),
        "After": eng_filled["Eng_little"].value_counts(dropna=False),
    }).fillna(0).astype(int)
    eng_compare.index = eng_compare.index.map(lambda v: "(blank)" if pd.isna(v) else v)
    st.dataframe(eng_compare)

    # --- Step 10: date + time -> datetime ---------------------------------
    st.subheader("Step 10: Combine date and time into one datetime column")
    first = eng_filled.iloc[0]
    st.write(
        "`date` and `time` were stored as two separate pieces of text (for example "
        f"`{first['date']}` and `{first['time']}`), so they can't be sorted or "
        "compared as times. They are joined into one real `datetime` column, and the "
        f"two text columns are dropped. Example: `{first['date']}` + `{first['time']}` "
        f"→ `{dated.iloc[0]['datetime']}`."
    )
    st.code(
        'df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"],\n'
        f'                                format="{DATETIME_FORMAT}")\n'
        'df = df.drop(columns=["date", "time"])',
        language="python",
    )
    st.write(
        f"Every row converted with no errors. Responses run from "
        f"**{dated['datetime'].min():%B %d, %Y}** to "
        f"**{dated['datetime'].max():%B %d, %Y}**."
    )

    # --- Step 11: normalize countries ------------------------------------
    st.subheader("Step 11: Normalize the country columns")
    st.write(
        "`countries` (every country a participant has lived in) and `currcountry` "
        "(where they live now) store countries as text lists, for example "
        "`South Africa, United Kingdom`. The same country is written several ways: "
        "with or without \"The\" (`The Netherlands`), in other languages (`Brasil`, "
        "`Norge`, `Россия`), with broken characters from a text encoding error "
        "(`TÃ¼rkiye`), and split by a comma inside its own name "
        "(`Congo, Democratic Republic`). This step fixes the names, and runs "
        "before rare countries are grouped, so a misspelled country is fixed "
        "instead of being counted as \"Other\"."
    )
    st.code(
        "def normalize_countries(column):\n"
        '    countries = df[column].str.strip(" ,").str.split(r"\\s*,\\s*", regex=True).explode()\n'
        "    countries = countries.replace(country_map)\n"
        "    for keyword, name in garbled_country_map.items():\n"
        "        countries[countries.str.contains(keyword, na=False)] = name\n"
        "    countries = countries[~countries.isin(junk)]\n"
        "    return (countries.groupby(level=0).agg(lambda x: sorted(set(x.dropna())))\n"
        "            .reindex(df.index, fill_value=[]))\n"
        "\n"
        "# Current country: capped at 1\n"
        'current = normalize_countries("currcountry")\n'
        'df["currcountry"] = current.apply(lambda x: x[0] if len(x) > 0 else None)\n'
        "\n"
        "# Countries lived in: capped at 3 columns, which replace \"countries\"\n"
        'lived = normalize_countries("countries")\n'
        "country_cols = pd.DataFrame(lived.str[:3].tolist(), index=lived.index)\n"
        'country_cols.columns = ["country_1", "country_2", "country_3"]\n'
        'df["countries_count"] = lived.str.len()',
        language="python",
    )
    st.markdown(
        f"""
1. **Split** each list at the commas, so every country gets its own row.
2. **Fix names**: variant and translated names (`country_map`, e.g. `Brasil`
   → `Brazil`), then names with broken characters, matched by a keyword
   (`garbled_country_map`, e.g. `TÃ¼rkiye` → `Turkey`).
3. **Drop junk**: pieces that are not countries (`{'`, `'.join(junk)}`), left over
   from bad input or a country name split at its comma.
4. **Remove repeats and sort**, so each country appears once per participant.
   `reindex` gives anyone with no country left an empty list instead of
   dropping them.
5. **`currcountry`** keeps one country. **`countries`** is replaced by
   `country_1` ... `country_{MAX_COUNTRIES}` in the same position, and
   `countries_count` keeps the total number of countries.
"""
    )

    country_rows = []
    for column in ["currcountry", "countries"]:
        raw = split_country_list(dated, column)
        if column == "currcountry":
            cleaned = countries_fixed["currcountry"].dropna()
            count = normalize_countries(dated, "currcountry").str.len()
        else:
            cleaned = countries_fixed[COUNTRY_COLUMNS].stack()
            count = countries_fixed["countries_count"]
        country_rows.append({
            "Column": column,
            "Spellings before": f"{raw.nunique():,}",
            "Countries after": f"{cleaned.nunique():,}",
            "Junk pieces removed": f"{raw.isin(junk).sum():,}",
            "Blank (no country)": f"{(count == 0).sum():,}",
            "Listed more than kept": f"{(count > (1 if column == 'currcountry' else MAX_COUNTRIES)).sum():,}",
        })
    st.dataframe(pd.DataFrame(country_rows), hide_index=True)

    over_current = int((normalize_countries(dated, "currcountry").str.len() > 1).sum())
    over_lived = int((countries_fixed["countries_count"] > MAX_COUNTRIES).sum())
    st.caption(
        f"{over_current:,} participants listed more than one current country, and "
        f"{over_lived:,} lived in more than {MAX_COUNTRIES} countries. Because the "
        "lists are sorted, they keep the first country (or first "
        f"{MAX_COUNTRIES}) in alphabetical order, not the first they listed. "
        "`countries_count` still shows the full number."
    )

    st.write("Example rows:")
    st.dataframe(
        pd.concat([dated[["countries", "currcountry"]].add_prefix("before: "),
                   countries_fixed[[*COUNTRY_COLUMNS, "countries_count", "currcountry"]]
                   .add_prefix("after: ")], axis=1)
        [countries_fixed["countries_count"] >= 2].head(5),
        hide_index=True,
    )

    # --- Step 12: rare countries -----------------------------------------
    st.subheader("Step 12: Group rare countries as \"Other\"")
    country_counts = countries_fixed["currcountry"].value_counts()
    rare = country_counts[country_counts < RARE_COUNTRY_LIMIT]
    st.write(
        f"`currcountry` has **{len(country_counts)}** different countries, but "
        f"**{len(rare)}** of them have fewer than {RARE_COUNTRY_LIMIT} participants. "
        "Groups that small are too small to compare reliably and would crowd "
        f"charts, so their **{rare.sum():,}** participants are grouped as \"Other\"."
    )
    st.code(
        'country_counts = df["currcountry"].value_counts()\n'
        f'rare_countries = country_counts[country_counts < {RARE_COUNTRY_LIMIT}].index\n'
        'df["currcountry"] = df["currcountry"].replace(rare_countries, "Other")',
        language="python",
    )
    st.write(
        f"Countries went from **{len(country_counts)}** to "
        f"**{countries_grouped['currcountry'].nunique()}** (including \"Other\"). "
        f"**{countries_grouped['currcountry'].isna().sum():,}** participants left `currcountry` "
        "blank; they are not counted as \"Other\" (Step 18 later labels them "
        "\"Unknown\")."
    )
    st.dataframe(countries_grouped["currcountry"].value_counts().head(10).rename("Participants"))

    # --- Step 13: languages ------------------------------------------------
    st.subheader("Step 13: Normalize languages into separate columns")
    st.write(
        "`natlangs` (native languages) and `primelangs` (primary languages) store "
        "every language a participant named in one piece of text, for example "
        "`Bengali, English`. That makes it hard to count or filter by language, and "
        "the same language is written several ways: translated names (`Magyar` for "
        "Hungarian, `Русский` for Russian), broken characters from a text encoding "
        "error (`TÃ¼rk` for Turkish), and several spellings of each Chinese language. "
        f"Each list is split and cleaned, then placed into up to {MAX_LANGUAGES} "
        "columns, one language per column."
    )
    st.code(
        "def normalize_languages(column):\n"
        '    languages = df[column].str.strip(" ,").str.split(r"\\s*,\\s*", regex=True).explode()\n'
        "    languages = languages.replace(language_map)\n"
        "    for keyword, name in garbled_map.items():\n"
        "        languages[languages.str.contains(keyword, na=False)] = name\n"
        "    languages = languages.replace(chinese_map)\n"
        "    return languages.groupby(level=0).agg(lambda x: sorted(set(x.dropna())))\n"
        "\n"
        'natlangs = normalize_languages("natlangs")\n'
        "nat_cols = pd.DataFrame(natlangs.str[:4].tolist(), index=natlangs.index)\n"
        '# ... same for "primelangs" -> prime_language_1 ... prime_language_4\n'
        'df["natlangs_count"] = natlangs.str.len()\n'
        "\n"
        'df = df.drop(columns=["natlangs", "primelangs"])',
        language="python",
    )
    st.markdown(
        """
1. **Split** the text at each comma, so every language gets its own row
   (`explode`). Stray commas and spaces at the ends are removed first.
2. **Fix names** in three passes: translated names (`language_map`), names with
   broken characters, matched by a keyword (`garbled_map`), and Chinese
   languages, shortened to one name each (`chinese_map`, e.g.
   `Chinese/Cantonese/Yue` → `Cantonese`).
3. **Remove repeats and sort.** `sorted(set(...))` keeps each language once per
   participant, in alphabetical order.
4. **One column per language.** The first 4 go into `language_1` ...
   `language_4` (and `prime_language_1` ... `prime_language_4`). Participants
   with fewer than 4 languages get blanks in the extra columns.
5. **Count** how many languages each participant listed in total
   (`natlangs_count`, `primelangs_count`).
6. **Drop the original columns.** `natlangs` and `primelangs` are removed,
   since the new columns hold the same languages in a cleaner form.
"""
    )

    lang_rows = []
    for column, names in LANGUAGE_COLUMNS.items():
        raw = countries_grouped[column].str.strip(" ,").str.split(r"\s*,\s*",
                                                                   regex=True).explode()
        cleaned = languages_split[names].stack()
        count = languages_split[f"{column}_count"]
        lang_rows.append({
            "Column": column,
            "Spellings before": f"{raw.nunique():,}",
            "Languages after": f"{cleaned.nunique():,}",
            "Blank (no language)": f"{(count == 0).sum():,}",
            "1 language": f"{(count == 1).sum():,}",
            f"2–{MAX_LANGUAGES} languages": f"{count.between(2, MAX_LANGUAGES).sum():,}",
            f"More than {MAX_LANGUAGES}": f"{(count > MAX_LANGUAGES).sum():,}",
        })
    st.dataframe(pd.DataFrame(lang_rows), hide_index=True)

    over = {c: int((languages_split[f"{c}_count"] > MAX_LANGUAGES).sum()) for c in LANGUAGE_COLUMNS}
    st.caption(
        f"Participants who listed more than {MAX_LANGUAGES} languages "
        f"({over['natlangs']:,} for natlangs, {over['primelangs']:,} for primelangs) "
        f"keep only the first {MAX_LANGUAGES} in alphabetical order, so a language "
        "they listed may not appear in the columns. Their `_count` column still "
        "shows the full number."
    )

    nat_cols = LANGUAGE_COLUMNS["natlangs"]
    english_not_first = (languages_split[nat_cols].eq("English").any(axis=1)
                         & languages_split["language_1"].ne("English"))
    st.markdown(
        "**Limitation: `language_1` is not always a person's main language.** Because "
        "the languages are sorted alphabetically, a participant who lists \"Cantonese, "
        "English\" gets `language_1` = Cantonese. "
        f"**{english_not_first.sum():,}** participants ({english_not_first.mean():.1%}) "
        "list English as a native language but have another language in `language_1`, "
        "mostly native speakers who also speak Cantonese, Dutch, Afrikaans or Arabic. "
        "This was tested by moving English to the front for these participants: "
        "**it does not have a large effect on the results.** The native-language "
        "chart keeps the same ranking (only Dutch, Danish, Cantonese and Czech shift, by "
        "0.015 or less), and both models' test R² change by less than 0.001. "
        "It is left as a known limitation."
    )

    st.write("Example rows (the `natlangs` and `primelangs` text is shown from "
             "before this step, since those columns are now dropped):")
    example_rows = pd.concat(
        [countries_grouped[["natlangs", "primelangs"]],
         languages_split[[*LANGUAGE_COLUMNS["natlangs"], "natlangs_count",
               *LANGUAGE_COLUMNS["primelangs"], "primelangs_count"]]],
        axis=1,
    )[languages_split["natlangs_count"] >= 2].head(5)
    st.dataframe(
        example_rows[["natlangs", *LANGUAGE_COLUMNS["natlangs"], "natlangs_count",
                      "primelangs", *LANGUAGE_COLUMNS["primelangs"],
                      "primelangs_count"]],
        hide_index=True,
    )

    # --- Step 14: regions --------------------------------------------------
    st.subheader("Step 14: Normalize the region columns")
    filled = {c: int((languages_split[c].notna()
                      & (languages_split[c] != "none")).sum()) for c in region_columns}
    st.write(
        "Regions were stored in four separate columns, one per country: "
        + ", ".join(f"`{c}` ({n:,} answers)" for c, n in filled.items())
        + ". Most participants have a blank or `none` in all four, so the columns "
        "are mostly empty. They are combined into `region_1` and `region_2`, and "
        "the names are cleaned: Irish counties written in English and Irish "
        "(`Dublin/Ath Cliath`) keep only the English name, two misspellings are "
        "fixed, and `none` is removed."
    )
    st.code(
        'region_columns = ["US_region", "UK_region", "Can_region", "Ir_region"]\n'
        "\n"
        "regions = pd.concat(\n"
        '    [df[c].str.strip(" ,").str.split(r"\\s*,\\s*", regex=True).explode()\n'
        "     for c in region_columns]\n"
        ")\n"
        'regions = regions.str.split("/").str[0]\n'
        "regions = regions.replace(region_map)\n"
        "regions = regions[~regions.isin(region_junk)]\n"
        "regions = (regions.groupby(level=0).agg(lambda x: sorted(set(x.dropna())))\n"
        "           .reindex(df.index, fill_value=[]))\n"
        "\n"
        "region_cols = pd.DataFrame(regions.str[:2].tolist(), index=regions.index)\n"
        'region_cols.columns = ["region_1", "region_2"]\n'
        'df["regions_count"] = regions.str.len()',
        language="python",
    )
    st.markdown(
        f"""
1. **Split and stack.** Each of the four columns is split at the commas, and
   the results are stacked together. Each participant keeps their row number,
   so a person's US and UK regions end up in the same group.
2. **Keep the English name.** Irish counties are written `English/Irish`, so
   only the part before `/` is kept (`Cork/Corcaigh` → `Cork`).
3. **Fix spellings** with `region_map` (`District of Columnbia` → `Washington DC`,
   `South Tiperary` → `South Tipperary`).
4. **Drop junk**: `{'`, `'.join(region_junk)}` are not regions.
5. **Remove repeats and sort**, so each region appears once per participant;
   anyone with no region gets an empty list.
6. **Two columns.** The first {MAX_REGIONS} go into `region_1` and `region_2`,
   placed where `US_region` was. The four old columns and `UK_constituency` are
   removed, and `regions_count` keeps the total number of regions.
"""
    )

    raw_regions = split_region_lists(languages_split)
    region_count = regions_fixed["regions_count"]
    st.dataframe(pd.DataFrame([{
        "Spellings before": f"{raw_regions.nunique():,}",
        "Regions after": f"{regions_fixed[REGION_COLUMNS].stack().nunique():,}",
        "Junk pieces removed": f"{raw_regions.isin(region_junk).sum():,}",
        "No region": f"{(region_count == 0).sum():,}",
        "1 region": f"{(region_count == 1).sum():,}",
        "2 regions": f"{(region_count == 2).sum():,}",
        f"More than {MAX_REGIONS}": f"{(region_count > MAX_REGIONS).sum():,}",
    }]), hide_index=True)

    constituency = languages_split["UK_constituency"]
    real_postcodes = constituency.notna() & ~constituency.isin(["none", "I don't know"])
    st.caption(
        f"{(region_count > MAX_REGIONS).sum():,} participants named more than "
        f"{MAX_REGIONS} regions and keep the first {MAX_REGIONS} in alphabetical "
        "order; `regions_count` still shows the full number. `UK_constituency` "
        f"held a UK postcode area (e.g. `EH`, `G`) for {real_postcodes.sum():,} "
        "participants; it is dropped along with the four region columns."
    )

    st.write("Example rows:")
    st.dataframe(
        pd.concat([languages_split[region_columns].add_prefix("before: "),
                   regions_fixed[[*REGION_COLUMNS, "regions_count"]].add_prefix("after: ")],
                  axis=1)[regions_fixed["regions_count"] >= 2].head(5),
        hide_index=True,
    )

    # --- Step 15: type -----------------------------------------------------
    st.subheader("Step 15: Normalize the type column")
    type_before = regions_fixed["type"]
    st.markdown(
        """
`type` records the group the original researchers (Hartshorne, Tenenbaum, &
Pinker) assigned each participant to when they built the grammar quiz's answer
key:

- **Native English speakers:** their native dialect, named by country (for
  example *United States*, *England*, *Canada*, or *Ebonics* for speakers of
  African American English).
- **Late learners:** their native language (for example *Finnish*, *Turkish*,
  or *German*).
- **Foreign speakers:** never assigned a group.

The researchers worked out the average answer to every quiz item within each
group and kept only the items that all native-dialect groups agreed on. Those
agreed answers became the basis of the `correct` and `elogit` scores. A
participant received a `type` only if they fit exactly one group: one native
language for late learners, or one country of residence for native speakers.
"""
    )
    st.write(
        f"Two things are cleaned. First, Chinese languages were written with a "
        f"\"(Chinese)\" suffix (e.g. `Mandarin (Chinese)`), unlike the language "
        f"columns from Step 13, so they are renamed to match (`Mandarin`). Second, "
        f"**{type_before.isna().sum():,}** rows ({type_before.isna().mean():.1%}) are "
        "blank. These are **not missing data**: they mark participants who did not "
        "belong to a single, clean group, so they are labeled `unassigned` instead "
        "of being left blank or removed."
    )
    st.code(
        'df["type"] = df["type"].replace(type_map)\n'
        'df["type"] = df["type"].fillna("unassigned")',
        language="python",
    )

    renamed = (pd.DataFrame({"Before": type_before, "After": type_fixed["type"]})
               [type_before.isin(type_map.keys())]
               .value_counts().rename("Participants").reset_index())
    st.write("Renamed Chinese groups:")
    st.dataframe(renamed, hide_index=True)

    st.write("Who is `unassigned`, by speaker category:")
    assigned_by_cat = pd.crosstab(
        type_fixed["speaker_cat"],
        type_fixed["type"].eq("unassigned").map({True: "unassigned", False: "assigned"}),
    )
    st.dataframe(assigned_by_cat)
    st.caption(
        "Every foreign speaker is unassigned, as expected. Native speakers and late "
        "learners are unassigned when they had more than one native language or "
        "country of residence. "
        f"`type` now has **{type_fixed['type'].nunique()}** values, including `unassigned`."
    )

    # --- Step 16: fix Lived_Eng_per ---------------------------------------
    st.subheader("Step 16: Fix Lived_Eng_per (recalculate blanks, cap at 1.0) and Eng_little")
    lived_before = type_fixed["Lived_Eng_per"]
    over_cap = lived_before > LIVED_ENG_PER_CAP
    recalculated = lived_share_to_recalculate(type_fixed)
    zero_years = recalculated & (type_fixed["age"] == type_fixed["Eng_start"])
    st.write(
        "`Lived_Eng_per` is the share of a participant's English-learning years "
        "spent living in an English-speaking country, calculated as "
        "`Eng_country_yrs ÷ (age − Eng_start)`. It should run from 0 (never) to 1 "
        "(the whole time). Two things were wrong with it:"
    )
    st.markdown(
        f"1. **{recalculated.sum():,} participants were asked about immersion but have "
        "a blank share.** The original researchers' script (`processing.R`) blanked "
        "every share above 1.1. These are mostly people who reported more years in an "
        "English-speaking country than years since they started learning, meaning they "
        "were the **most** immersed. Left blank, models would fill them with 0 "
        "(\"no immersion\"), the opposite of the truth. Their share is recalculated "
        f"from their own answers. {zero_years.sum():,} of them started learning English "
        "the same year they took the quiz (0 years to divide by), so they get 1.0 if they "
        "lived in an English-speaking country and 0 if not.\n"
        f"2. **{over_cap.sum():,} participants have a share above 1**, up to "
        f"**{lived_before.max():.2f}**, which is impossible for a share of time."
    )
    st.code(
        'blank = (df["asked_immersion"].eq(1) & df["Lived_Eng_per"].isna()\n'
        '         & df["Eng_country_yrs"].notna())\n'
        'years_learning = df["age"] - df["Eng_start"]\n'
        'share = (df["Eng_country_yrs"] / years_learning.where(years_learning > 0)).where(\n'
        '    years_learning > 0, (df["Eng_country_yrs"] > 0).astype(float))\n'
        'df.loc[blank, "Lived_Eng_per"] = share[blank]\n'
        f'df["Lived_Eng_per"] = df["Lived_Eng_per"].clip(upper={LIVED_ENG_PER_CAP})',
        language="python",
    )
    st.markdown(
        "**Why values go above 1:** these participants reported more years in the "
        "country than years since they started learning English, most likely by "
        "counting time they lived there before they began learning. They were "
        "immersed for their whole learning period, so 1.0 is the honest value. "
        "`clip(upper=1.0)` changes only values above 1.0. Blanks for people who were "
        "**not asked** stay blank."
    )

    st.write("Recalculated shares (first 5 rows):")
    filled_example = type_fixed.loc[recalculated, ["age", "Eng_start", "Eng_country_yrs",
                                                   "Lived_Eng_per"]].head(5)
    filled_example = filled_example.rename(columns={"Lived_Eng_per": "Lived_Eng_per before"})
    filled_example["age − Eng_start"] = filled_example["age"] - filled_example["Eng_start"]
    filled_example["Lived_Eng_per after"] = lived_capped.loc[filled_example.index, "Lived_Eng_per"]
    st.dataframe(filled_example[["age", "Eng_start", "age − Eng_start", "Eng_country_yrs",
                                 "Lived_Eng_per before", "Lived_Eng_per after"]],
                 hide_index=True)
    st.caption(
        f"Of the {recalculated.sum():,} recalculated: "
        f"{int((lived_capped.loc[recalculated, 'Lived_Eng_per'] == 1).sum()):,} became 1.0 "
        f"and {int((lived_capped.loc[recalculated, 'Lived_Eng_per'] == 0).sum()):,} became 0. "
        "The table below shows how their `Eng_little` group changes."
    )

    st.markdown(
        "**Updating `Eng_little`.** These participants were \"unclassified\" in Step 9b "
        "only because their share was blank. The original researchers label a learner "
        f"**\"lot\"** when more than {LOT_SHARE:.0%} of their learning time was spent in "
        "an English-speaking country, so recalculated learners who now meet that rule "
        "are relabeled \"lot\"."
    )
    st.code(
        'lot = (blank & (df["Lived_Eng_per"] > 0.9) & (df["Eng_start"] > 0)\n'
        '       & df["Eng_little"].eq("unclassified"))\n'
        'df.loc[lot, "Eng_little"] = "lot"',
        language="python",
    )
    order = ["little", "some", "lot", "unclassified", "monoeng", "bileng"]
    st.dataframe(pd.DataFrame({
        "Before": type_fixed["Eng_little"].value_counts(),
        "After": lived_capped["Eng_little"].value_counts(),
    }).reindex([g for g in order if g in type_fixed["Eng_little"].unique()]).fillna(0).astype(int))

    st.write("Capped shares (first 5 rows):")
    example = type_fixed.loc[over_cap, ["age", "Eng_start", "Eng_country_yrs",
                                        "Lived_Eng_per"]].head(5)
    example = example.rename(columns={"Lived_Eng_per": "Lived_Eng_per before"})
    example["age − Eng_start"] = example["age"] - example["Eng_start"]
    example["Lived_Eng_per after"] = data.loc[example.index, "Lived_Eng_per"]
    st.dataframe(example[["age", "Eng_start", "age − Eng_start", "Eng_country_yrs",
                          "Lived_Eng_per before", "Lived_Eng_per after"]],
                 hide_index=True)

    st.dataframe(pd.DataFrame({
        "Before": lived_before.describe()[["count", "min", "mean", "max"]],
        "After": lived_capped["Lived_Eng_per"].describe()[["count", "min", "mean", "max"]],
    }).round(3).T)
    st.caption(
        "Step 9b used `Lived_Eng_per` between 0.1 and 0.9 to label Eng_little "
        "\"some\". Capped and recalculated values are 0 or 1.0, outside that range, "
        "so no \"some\" labels change; only \"unclassified\" learners move to \"lot\"."
    )

    # --- Step 17: rare languages and regions -----------------------------
    st.subheader("Step 17: Group rare languages and regions as \"Other\"")
    st.write(
        "Steps 13 and 14 left many languages and regions that only a handful of "
        f"participants share. As with countries in Step 12, any value shared by "
        f"fewer than {RARE_VALUE_LIMIT} people is too small a group to compare "
        "reliably, so it is replaced with \"Other\"."
    )
    st.code(
        "def group_rare(columns, cutoff=30):\n"
        "    values = df[columns].stack().dropna()\n"
        "    counts = values.value_counts()\n"
        "    rare = counts[counts < cutoff].index\n"
        '    values = values.replace(rare, "Other")\n'
        "    values = values.groupby(level=0).agg(lambda x: list(dict.fromkeys(x)))\n"
        "    grouped = pd.DataFrame(values.tolist(), index=values.index).reindex(df.index)\n"
        "    grouped.columns = columns[:grouped.shape[1]]\n"
        "    for col in columns:\n"
        "        df[col] = grouped[col] if col in grouped.columns else None\n"
        "\n"
        'group_rare(["language_1", "language_2", "language_3", "language_4"])\n'
        'group_rare(["prime_language_1", "prime_language_2", "prime_language_3", "prime_language_4"])\n'
        'group_rare(["region_1", "region_2"])',
        language="python",
    )
    st.markdown(
        """
1. **Count across the whole group.** `stack()` puts all of a group's columns
   into one list, so a language is counted across `language_1`–`language_4`
   together. A language that appears 20 times as `language_1` and 15 times as
   `language_2` is shared by 35 people and is kept. `dropna()` removes the blank
   cells, because in pandas 3 `stack()` keeps them.
2. **Replace rare values** (fewer than 30 people) with "Other".
3. **Remove repeated "Other".** `dict.fromkeys(x)` removes repeats while keeping
   the order, so a participant with two rare languages ends up with one "Other",
   not two.
4. **Write back.** The values are written back into the original columns, moving
   up to fill any gap left by a removed "Other". Rows with nothing in that group
   stay blank.
"""
    )

    rare_rows = []
    for name, columns in RARE_GROUPS.items():
        before = lived_capped[columns].stack().dropna()
        after = rare_grouped[columns].stack().dropna()
        counts = before.value_counts()
        rare = counts[counts < RARE_VALUE_LIMIT]
        other_before = int(before.eq("Other").groupby(level=0).any().sum())
        rare_rows.append({
            "Group": name,
            "Values before": f"{before.nunique():,}",
            "Rare values": f"{len(rare):,}",
            "Entries replaced": f"{rare.sum():,}",
            "Values after": f"{after.nunique():,}",
            "People with \"Other\" before": f"{other_before:,}",
            "People with \"Other\" after": f"{int(after.eq('Other').groupby(level=0).any().sum()):,}",
            "Entries removed as repeats": f"{len(before) - len(after):,}",
        })
    st.dataframe(pd.DataFrame(rare_rows), hide_index=True)
    st.caption(
        "Some participants already had \"Other\" before this step, because it was "
        "one of the original answer choices (e.g. `Other` in natlangs). "
        "The `_count` columns are not changed: they still give the number of "
        "languages or regions each participant originally listed, which can now be "
        "more than the number of filled columns when several rare values became "
        "one \"Other\"."
    )

    st.write("Example rows where repeated \"Other\" was merged:")
    lang_cols = RARE_GROUPS["Native languages"]
    merged = lived_capped[lang_cols].notna().sum(axis=1) > rare_grouped[lang_cols].notna().sum(axis=1)
    st.dataframe(
        pd.concat([lived_capped.loc[merged, lang_cols].add_prefix("before: "),
                   rare_grouped.loc[merged, lang_cols].add_prefix("after: ")], axis=1).head(5),
        hide_index=True,
    )

    # --- Step 18: Unknown fill --------------------------------------------
    st.subheader("Step 18: Label blank country and first language \"Unknown\"")
    blanks_before = rare_grouped[unknown_cols].isna().sum()
    st.write(
        "Blank values are skipped by pandas counts and dropped by models, so these "
        "participants would quietly disappear from any chart or model that uses "
        "these columns. Labeling them \"Unknown\" keeps them in the data as their "
        "own group."
    )
    st.code(
        'unknown_cols = ["currcountry", "language_1", "prime_language_1"]\n'
        'df[unknown_cols] = df[unknown_cols].fillna("Unknown")',
        language="python",
    )
    st.dataframe(pd.DataFrame({
        "Blank before": blanks_before,
        "\"Unknown\" after": data[unknown_cols].eq("Unknown").sum(),
        "Blank after": data[unknown_cols].isna().sum(),
    }))
    st.markdown(
        "Only `language_1` and `prime_language_1` are filled: a participant with no "
        "language at all now has \"Unknown\" as their first language, while "
        "`language_2`–`language_4` stay blank, because a blank there just means "
        "they listed fewer languages.\n\n"
        "**Not filled on purpose:** `Eng_country_yrs`, `Lived_Eng_per` and "
        "`house_Eng`. Their blanks mean the participant was **not asked**, which is "
        "different from \"Unknown\" or 0, so they stay blank in the saved data. "
        "Models fill them with 0 on a copy, using `prepare_for_model()` in "
        "`helpers.py`; charts never do, because 0-filled values would pull averages "
        "and correlations toward 0. `asked_immersion` (Step 9a) lets a model tell "
        "those filled 0s apart from real ones."
    )
    immersion_blanks = data[["Eng_country_yrs", "Lived_Eng_per", "house_Eng"]].isna().sum()
    st.caption("Still blank (not asked): " + ", ".join(
        f"`{c}` {n:,}" for c, n in immersion_blanks.items()) + ".")

    low_effort = int((data["elogit"] < 0).sum()) if "elogit" in data.columns else 0
    st.caption(f"Not applied: removing low-effort responses (`elogit < 0`, under "
               f"50% correct) would remove {low_effort:,} more participants.")

    # --- Validate results -------------------------------------------------
    st.subheader("Validate results")
    st.write("Remaining blanks in the \"Unknown\" columns (should all be 0):")
    st.code('print(df[unknown_cols].isna().sum())', language="python")
    unknown_check = data[unknown_cols].isna().sum()
    st.dataframe(unknown_check.rename("Blank"))
    if unknown_check.sum() == 0:
        st.write("No blanks remain in these columns.")
    else:
        st.warning(f"{unknown_check.sum():,} blanks remain; check Step 18.")

    # --- Save clean data --------------------------------------------------
    st.subheader("Save clean data")
    csv_note = ("A CSV can't store dates, whole numbers with blanks, or the order of "
                "education levels, so chart and model files should read it with "
                "`load_data()` from `helpers.py`, which restores them.")
    if save_path is not None:
        saved_path = save_clean_data(data, save_path)
        st.code('df.to_csv("data/sample_50k_analysis.csv", index=False)', language="python")
        st.write(f"The cleaned data ({len(data):,} rows, {data.shape[1]} columns) is "
                 f"saved to `data/sample_50k_analysis.csv`. {csv_note}")
        st.caption(f"Saved to {saved_path}")
    else:
        clean_name = f"{os.path.splitext(source_name)[0]}_clean.csv"
        st.write(f"The cleaned data ({len(data):,} rows, {data.shape[1]} columns) is "
                 "not saved to the project, so `data/sample_50k_analysis.csv` "
                 f"(cleaned from data.csv) is left unchanged. Download it below. "
                 f"{csv_note}")
        st.download_button("Download cleaned CSV", data.to_csv(index=False),
                           file_name=clean_name, mime="text/csv")

    st.subheader("Result")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows before", f"{rows_before:,}")
    col2.metric("Rows after", f"{len(data):,}", delta=f"{len(data) - rows_before:,}")
    col3.metric("Columns", f"{data.shape[1]}", delta=f"{data.shape[1] - raw_data.shape[1]}")
    col4.metric("Unique ids", f"{data['id'].nunique():,}")

    if "speaker_cat" in data.columns:
        st.write("Check that the sample keeps the same mix of `speaker_cat` "
                 "as the full data:")
        mix = pd.DataFrame({
            "Full data (%)": raw_data["speaker_cat"].value_counts(normalize=True) * 100,
            "Sample (%)": data["speaker_cat"].value_counts(normalize=True) * 100,
        }).round(1)
        st.dataframe(mix)

    # --- Before and after preview ------------------------------------------
    st.subheader("Before and after preview")
    st.write(
        "The same participants, shown as they were in the sample before any "
        "cleaning (after Step 2) and as they are after every cleaning step. Rows "
        "are in the same order in both tables, so row 1 is the same person in each."
    )
    preview_rows = st.slider("Rows to preview", min_value=5, max_value=50, value=10,
                             step=5)

    before_preview = sampled.head(preview_rows)
    after_preview = data.head(preview_rows)
    same_people = (before_preview["id"].astype(int).values
                   == after_preview["id"].values).all()

    st.markdown(f"**Before cleaning:** {len(sampled):,} rows × "
                f"{sampled.shape[1]} columns")
    st.dataframe(before_preview, hide_index=True)

    st.markdown(f"**After cleaning:** {len(data):,} rows × {data.shape[1]} columns")
    st.dataframe(after_preview, hide_index=True)

    if not same_people:
        st.warning("The two previews do not show the same participants in the "
                   "same order.")

    removed = [c for c in sampled.columns if c not in data.columns]
    added = [c for c in data.columns if c not in sampled.columns]
    q_removed = [c for c in removed if pd.Series([c]).str.match(Q_COLUMN_PATTERN)[0]]
    other_removed = [c for c in removed if c not in q_removed]
    with st.expander(f"Column changes: {len(removed)} removed, {len(added)} added"):
        st.markdown(
            f"**Removed ({len(removed)}):** {len(q_removed)} question columns "
            f"(`{q_removed[0]}` ... `{q_removed[-1]}`), plus "
            + ", ".join(f"`{c}`" for c in other_removed) + "."
            if q_removed else
            f"**Removed ({len(removed)}):** " + ", ".join(f"`{c}`" for c in removed) + "."
        )
        st.markdown(f"**Added ({len(added)}):** "
                    + ", ".join(f"`{c}`" for c in added) + ".")
        st.caption("Columns kept under the same name may still have been changed, "
                   "e.g. `education`, `currcountry`, `type` and `Eng_little`.")

    return data


if uploaded_file is not None:
    raw_data = load_data(uploaded_file)
    source_name = uploaded_file.name
else:
    raw_data = load_data(DEFAULT_DATA_PATH)
    source_name = "data.csv"

missing = missing_columns(raw_data)
if missing:
    st.error(
        f"`{source_name}` can't be cleaned because it is missing these columns: "
        + ", ".join(f"`{c}`" for c in missing)
        + ". Upload a file with the same columns as data.csv."
    )
    st.stop()

data = show_data_cleaning(
    raw_data, source_name,
    save_path=ANALYSIS_PATH if uploaded_file is None else None,
)


# ---------------------------------------------------------------------------
# Data summary: describe the cleaned data, show it, and keep it as text so
# it can be sent to Claude
# ---------------------------------------------------------------------------
# If a different file is loaded, clear the old AI answer so it is regenerated.
if st.session_state.get("source_name") != source_name:
    st.session_state.source_name = source_name
    st.session_state.overview = None
    st.session_state.EDA_figure = None
    st.session_state.EDA_figure_code = None
    st.session_state.stats_interpretation = None
    st.session_state.ml_interpretation = None
    st.session_state.rf_interpretation = None
    st.session_state.eda_summaries = None

st.header("Data Summary")

st.subheader("Data Preview")
st.dataframe(data.head())

summary = f"""
Dataset shape:
{data.shape}

Columns:
{data.dtypes}

Missing Values:
{data.isnull().sum()}

Basic statistics:
{data.describe(include='all').transpose().to_string()}
"""

st.dataframe(data.describe(include="all").transpose().astype(str))


# ---------------------------------------------------------------------------
# AI overview: Claude reviews the summary. The answer is kept in
# st.session_state so it is only requested once per session.
# ---------------------------------------------------------------------------
if "overview" not in st.session_state:
    st.session_state.overview = None

if st.session_state.overview is None:

    prompt = f"""
    You are a data analyst.

    Analyze the following dataset summary and give:
    1. Data quality assessment
    2. Key insights
    3. Possible use cases
    4. Risks or issues

    Dataset:
    {summary}
    """
    with st.spinner("Claude is analyzing the dataset..."):
        st.session_state.overview = ask_claude(prompt)


st.subheader("AI Analysis Overview")
st.write(st.session_state.overview)


# ---------------------------------------------------------------------------
# EDA: Claude suggests plots that answer the research questions, returned as
# JSON (plot_type, columns, reason). Kept in st.session_state like the overview.
# ---------------------------------------------------------------------------
st.header("Exploratory Data Analysis")

if "EDA_figure" not in st.session_state:
    st.session_state.EDA_figure = None

if st.session_state.EDA_figure is None:

    prompt = f"""
    You are a senior data scientist.

    Dataset Summary:

    {summary}

    The data has already been cleaned, so I do not need any cleaning suggestions.

    My research questions are the following:

    1. Starting age: Does the age you started learning English affect your grammar score, and if so, does it create a noticeable gap in scores?
    2. Immersion: Do non-native participants who experienced immersion score better than non-native participants who did not?
    3. Speaker groups: How do the speaker groups (native, late learners and foreign speakers) compare?
    4. Native language: Does your native language matter? Do people whose native language is similar to English typically score better?
    5. Number of languages: Does speaking a lot of languages make your English better or worse? For non-natives, how do monolingual learners compare to bilingual or trilingual learners in terms of scores?
    6. Country: Does your country of birth, or the country where you grew up, affect your score?
    7. Education: Does education matter? Do more educated participants score better or worse?
    8. Amount of English practice: Is there a point of diminishing returns in time spent learning the language? Basically, how do the little, some and a lot groups compare in terms of score? Do participants in the a lot group score much higher?
    9. Ebonics: How do Ebonics-speaking participants score compared to non-Ebonics speakers, considering the test is not designed for Ebonics speakers?
    10. Time of the test: Does the time a participant took the test have a noticeable effect on scores, overall or within groups?

    Please return a JSON object describing which EDA plots should be generated to answer these questions.

    Always include one correlation heatmap of the numeric variables, to show the general correlation between variables.

    For each plot, include:
    - plot_type
    - columns
    - reason

    Only return JSON
    """
    with st.spinner("Claude is suggesting plots..."):
        st.session_state.EDA_figure = ask_claude(prompt)

st.subheader("AI Suggested Plot")
st.write(st.session_state.EDA_figure)


# ---------------------------------------------------------------------------
# Chosen plots: 6 of Claude's suggestions, picked so each one answers a
# different research question with a different chart, using only columns
# the cleaned data already has
# ---------------------------------------------------------------------------
EDA_PLOTS = [
    {"plot_type": "heatmap",
     "columns": ["numeric columns"],
     "reason": "General overview: which variables move with the grammar score, "
               "and which overlap with each other."},
    {"plot_type": "scatterplot",
     "columns": ["Eng_start", "elogit"],
     "reason": "Q1: Does the age you started learning English affect your score, "
               "and is there a noticeable gap? Learners only."},
    {"plot_type": "violinplot",
     "columns": ["speaker_cat", "elogit"],
     "reason": "Q3: How do native speakers, late learners and foreign speakers compare?"},
    {"plot_type": "pointplot",
     "columns": ["Eng_little", "elogit"],
     "reason": "Q8: How do little, some and a lot of immersion compare, and is "
               "there a point of diminishing returns? Learners only."},
    {"plot_type": "boxplot",
     "columns": ["education", "elogit", "speaker_cat"],
     "reason": "Q7: Do more educated participants score better or worse?"},
    {"plot_type": "barplot",
     "columns": ["language_1", "elogit"],
     "reason": "Q4: Does your native language matter? Learners only, the 20 most "
               "common languages."},
]


# ---------------------------------------------------------------------------
# AI plot code: Claude writes code for the chosen plots. It is shown on the
# page but not run; the plots below are built by hand from the same list.
# ---------------------------------------------------------------------------
if "EDA_figure_code" not in st.session_state:
    st.session_state.EDA_figure_code = None

if st.session_state.EDA_figure_code is None:
    prompt = f"""
        You are an expert Python data visualization assistant.

        Dataset Summary:

        {summary}

        Write clear, executable Python code using Matplotlib and Seaborn to create one figure for each plot in the JSON specification.

        I will provide:
        1. A pandas DataFrame named `data`
        2. A JSON specification describing the {len(EDA_PLOTS)} plots

        Requirements:
        - Use `matplotlib.pyplot` and `seaborn`.
        - Create one figure for each plot.
        - Use only columns that exist in `data`. Do not invent column names or data.
        - If a required column or setting is missing or invalid, add a short Python comment identifying the issue and use a reasonable fallback.

        <json_specification>
        {json.dumps(EDA_PLOTS, indent=2)}
        </json_specification>
    """
    with st.spinner("Claude is writing plot code..."):
        st.session_state.EDA_figure_code = ask_claude(prompt)

st.subheader("AI Suggested Plot code")
st.write(st.session_state.EDA_figure_code)


# ---------------------------------------------------------------------------
# Data visualization: the chosen plots, built by hand (safer than running
# AI code). Each plot checks its columns first and explains if any are missing.
# Every figure is built first, then Claude writes a 1-2 sentence summary of
# each one through LangChain (all in one batch), and the plots are shown
# with their summaries underneath.
# ---------------------------------------------------------------------------
st.subheader("Data Visualization")

learners = data[data["speaker_cat"] != "native"] if "speaker_cat" in data.columns else data
speaker_order = ([c for c in ["native", "late", "foreign"] if c in data["speaker_cat"].unique()]
                 if "speaker_cat" in data.columns else None)

eda_figures = []  # one entry per plot: its number, title, figure, caption and numbers


def add_plot(number, title, columns, build):
    """Build one plot if its columns exist. build() returns (fig, caption, facts)."""
    missing = [c for c in columns if c not in data.columns]
    entry = {"number": number, "title": title, "missing": missing, "fig": None}
    if not missing:
        entry["fig"], entry["caption"], entry["facts"] = build()
    eda_figures.append(entry)


# --- Plot 1: correlation heatmap ---------------------------------------------
def build_heatmap():
    numeric = data.select_dtypes("number").drop(columns=["id"], errors="ignore").astype(float)
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    with_score = corr["elogit"].drop(["elogit", "correct"], errors="ignore").dropna()
    facts = ("Correlation of each numeric column with elogit, strongest first:\n"
             + with_score.reindex(with_score.abs().sort_values(ascending=False).index)
             .round(2).to_string())
    caption = ("Blank immersion values (not asked) are left out of each pair, not counted as 0. "
               "The blank squares between `asked_immersion` and the immersion columns are "
               "expected: everyone with an immersion value has `asked_immersion` = 1, so there "
               "is no variation to correlate.")
    return fig, caption, facts


add_plot(1, "Correlation between numeric variables", ["elogit"], build_heatmap)


# --- Plot 2: starting age vs. score -----------------------------------------
def build_starting_age():
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.scatterplot(x="Eng_start", y="elogit", data=learners, ax=ax,
                    alpha=0.05, s=10, color="gray", label="Participants")
    by_age = learners.groupby("Eng_start")["elogit"].agg(["mean", "size"])
    by_age = by_age[by_age["size"] >= 30]
    ax.plot(by_age.index, by_age["mean"], color="crimson", linewidth=2.5,
            label="Average score (ages with 30+ people)")
    ax.set_title("Grammar Score by Age Started Learning English (learners)")
    ax.set_xlabel("Age started learning English (Eng_start)")
    ax.set_ylabel("Grammar score (elogit)")
    ax.legend()
    plt.tight_layout()
    facts = ("Average elogit and number of learners at each starting age (ages with 30+ "
             "learners):\n" + by_age.round(3).to_string())
    return fig, None, facts


add_plot(2, "Starting age vs. grammar score", ["Eng_start", "elogit", "speaker_cat"],
         build_starting_age)


# --- Plot 3: speaker groups -------------------------------------------------
def build_speaker_groups():
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(x="speaker_cat", y="elogit", data=data, order=speaker_order, ax=ax, cut=0)
    ax.set_title("Grammar Score Distribution by Speaker Group")
    ax.set_xlabel("Speaker group (speaker_cat)")
    ax.set_ylabel("Grammar score (elogit)")
    plt.tight_layout()
    groups = data.groupby("speaker_cat")["elogit"].agg(["mean", "median", "std", "size"])
    facts = "elogit by speaker group:\n" + groups.reindex(speaker_order).round(3).to_string()
    if {"Eng_country_yrs", "Eng_start"} <= set(data.columns):
        background = (data.groupby("speaker_cat")[["Eng_start", "Eng_country_yrs"]].mean()
                      .reindex(speaker_order).round(1))
        facts += ("\n\nBackground of each group (averages; Eng_country_yrs counts only people "
                  "asked):\n" + background.to_string()
                  + "\nForeign speakers spent far more years in an English-speaking country "
                  "than late learners, so foreign speakers are the more immersed learner group.")
    return fig, None, facts


add_plot(3, "Scores by speaker group", ["speaker_cat", "elogit"], build_speaker_groups)


# --- Plot 4: amount of immersion --------------------------------------------
def build_immersion():
    immersion_order = ["little", "some", "lot"]
    immersion = learners[learners["Eng_little"].isin(immersion_order)]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.pointplot(x="Eng_little", y="elogit", data=immersion,
                  order=immersion_order, errorbar=("ci", 95), ax=ax)
    ax.set_title("Average Grammar Score by Amount of Immersion (learners)")
    ax.set_xlabel("Time spent in an English-speaking country (Eng_little)")
    ax.set_ylabel("Average grammar score (elogit), 95% CI")
    plt.tight_layout()
    groups = (immersion.groupby("Eng_little")["elogit"].agg(["mean", "median", "size"])
              .reindex(immersion_order))
    caption = ("People per group: " + ", ".join(f"{g} {n:,}" for g, n in groups["size"].items())
               + ". Natives (`monoeng`, `bileng`) and `unclassified` learners are left out. "
               "The y-axis does not start at 0, which makes the gaps look larger.")
    facts = "elogit by amount of immersion (learners):\n" + groups.round(3).to_string()

    # The groups mix two kinds of learners: "little" is mostly late learners and "lot"
    # mostly foreign speakers, so the combined line partly reflects who is in each group.
    by_type = (immersion.pivot_table(index="Eng_little", columns="speaker_cat", values="elogit",
                                     aggfunc=["mean", "size"], observed=True)
               .reindex(immersion_order))
    if {"foreign", "late"} <= set(immersion["speaker_cat"]):
        mean, size = by_type["mean"], by_type["size"]
        foreign_share = size["foreign"] / size.sum(axis=1)
        caption += (
            " **Who is in each group matters:** foreign speakers make up "
            + ", ".join(f"{foreign_share[g]:.0%} of \"{g}\"" for g in immersion_order[:-1])
            + f" and {foreign_share[immersion_order[-1]]:.0%} of \"{immersion_order[-1]}\". Split by learner type, foreign speakers keep improving ("
            + " → ".join(f"{mean.loc[g, 'foreign']:.2f}" for g in immersion_order)
            + "), while late learners level off ("
            + " → ".join(f"{mean.loc[g, 'late']:.2f}" for g in immersion_order)
            + f"; only {int(size.loc['lot', 'late']):,} late learners are in \"lot\"). "
            "So the flattening between \"some\" and \"lot\" is partly a change in who is in "
            "the group, not only diminishing returns."
        )
        facts += ("\n\nThe same averages split by learner type (mean elogit, then people):\n"
                  + by_type.round(3).to_string()
                  + "\nThe share of foreign speakers rises from little to lot, so the combined "
                  "line mixes two groups: foreign speakers keep improving with immersion, while "
                  "late learners level off. Do not call the flattening purely diminishing returns.")
    return fig, caption, facts


add_plot(4, "Little, some and a lot of immersion", ["Eng_little", "elogit", "speaker_cat"],
         build_immersion)


# --- Plot 5: education ------------------------------------------------------
def build_education():
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(x="education", y="elogit", hue="speaker_cat", data=data,
                hue_order=speaker_order, fliersize=1, ax=ax)
    ax.set_title("Grammar Score by Education Level and Speaker Group")
    ax.set_xlabel("Education")
    ax.set_ylabel("Grammar score (elogit)")
    ax.legend(title="Speaker group")
    plt.tight_layout()
    medians = (data.pivot_table(index="education", columns="speaker_cat", values="elogit",
                                aggfunc="median", observed=True)[speaker_order])
    facts = "Median elogit by education level (rows) and speaker group (columns):\n" \
            + medians.round(2).to_string()
    return fig, None, facts


add_plot(5, "Scores by education level", ["education", "elogit", "speaker_cat"], build_education)


# --- Plot 6: native language ------------------------------------------------
def build_native_language():
    real_languages = learners[~learners["language_1"].isin(["Unknown", "Other", "English"])]
    top_languages = real_languages["language_1"].value_counts().head(20)
    language_data = real_languages[real_languages["language_1"].isin(top_languages.index)]
    by_language = (language_data.groupby("language_1")["elogit"].mean()
                   .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.barplot(y="language_1", x="elogit", data=language_data,
                order=by_language.index, errorbar=("ci", 95), ax=ax)
    ax.set_yticks(range(len(by_language)))
    ax.set_yticklabels([f"{lang} (n={top_languages[lang]:,})" for lang in by_language.index])
    ax.set_title("Average Grammar Score by Native Language (learners, 20 most common)")
    ax.set_xlabel("Average grammar score (elogit), 95% CI")
    ax.set_ylabel("Native language (language_1)")
    plt.tight_layout()
    caption = ("`language_1` is the first native language alphabetically. "
               "`Unknown`, `Other` and `English` are left out. Limitation: about 1% of "
               "participants list English but have another language first "
               "alphabetically (see Step 13); a test with English listed first did not "
               "have a large effect on this chart.")
    facts = ("Average elogit and number of learners by native language, highest first:\n"
             + pd.DataFrame({"mean": by_language, "learners": top_languages}).loc[by_language.index]
             .round(3).to_string())
    return fig, caption, facts


add_plot(6, "Scores by native language", ["language_1", "elogit", "speaker_cat"],
         build_native_language)


# --- Claude summarizes every plot through LangChain (one batch) --------------
if st.session_state.get("eda_summaries") is None:
    requests = {}
    for plot in eda_figures:
        if plot["fig"] is None:
            continue
        prompt = (
            "You are a senior data scientist summarizing one chart for a student data "
            "science report. The data is a cleaned 50,000-participant sample of an online "
            "English grammar quiz; the score is elogit (higher is better). Learners = late "
            "+ foreign speakers.\n\n"
            f"Chart: {plot['title']}\n"
            f"Research question: {EDA_PLOTS[plot['number'] - 1]['reason']}\n\n"
            f"The numbers behind the chart (use only these):\n{plot['facts']}\n\n"
            "The chart is attached as an image. In 1 to 2 sentences (at most 45 words), "
            "state the main finding and what it means for the research question. Plain "
            "text only, no markdown."
        )
        requests[plot["number"]] = [HumanMessage(content=[
            {"type": "text", "text": prompt}, figure_to_image(plot["fig"])])]
    with st.spinner("Claude is summarizing each plot..."):
        try:
            answers = ask_claude_many(list(requests.values())) if requests else []
            st.session_state.eda_summaries = dict(zip(requests, answers))
        except Exception as error:
            st.session_state.eda_summaries = {"error": f"Claude could not summarize the plots: {error}"}

# --- Show each plot with its caption and Claude's summary ---------------------
summaries = st.session_state.eda_summaries
if "error" in summaries:
    st.warning(summaries["error"])
for plot in eda_figures:
    st.markdown(f"**{plot['number']}. {plot['title']}**")
    st.caption(EDA_PLOTS[plot["number"] - 1]["reason"])
    if plot["fig"] is None:
        st.warning("Columns not found: " + ", ".join(f"`{c}`" for c in plot["missing"]))
        continue
    st.pyplot(plot["fig"])
    plt.close(plot["fig"])
    if plot["caption"]:
        st.caption(plot["caption"])
    if plot["number"] in summaries:
        st.markdown(f"**Finding (Claude via LangChain):** {summaries[plot['number']]}")


# ---------------------------------------------------------------------------
# Statistical analysis: a t-test, an ANOVA and a correlation test, each tied
# to a research question. Each test states its hypotheses, why it fits, and
# its statistic and p-value; Claude (through LangChain) interprets the result.
# ---------------------------------------------------------------------------
ALPHA = 0.05

st.header("Statistical Analysis")
st.write(
    f"Each test checks whether a pattern in the charts could just be chance. A result "
    f"is **statistically significant** when the p-value is below **{ALPHA}**, meaning "
    "a difference this large would be very unlikely if the null hypothesis were true. "
    "With tens of thousands of participants, even small differences come out "
    "significant, so each test also reports an **effect size** that shows how big "
    "the difference is in practice."
)


def format_p(p):
    """p-values this small round to 0 in the computer, so show them as a bound."""
    if p == 0:
        return "< 1e-300"
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


@st.cache_data
def run_t_test(df):
    """Welch's t-test: learners with immersion vs. without (among those asked)."""
    asked = df[(df["speaker_cat"] != "native") & (df["asked_immersion"] == 1)]
    yes = asked.loc[asked["Eng_country_yrs"] > 0, "elogit"]
    no = asked.loc[asked["Eng_country_yrs"] == 0, "elogit"]
    result = stats.ttest_ind(yes, no, equal_var=False)
    pooled_sd = (((len(yes) - 1) * yes.var() + (len(no) - 1) * no.var())
                 / (len(yes) + len(no) - 2)) ** 0.5
    return {
        "Test": "Welch's two-sample t-test",
        "Group sizes": f"some immersion {len(yes):,}; no immersion {len(no):,}",
        "Group means (elogit)": f"some immersion {yes.mean():.3f}; no immersion {no.mean():.3f}",
        "Difference in means": f"{yes.mean() - no.mean():.3f}",
        "Test statistic": f"t = {result.statistic:.2f} (df = {result.df:,.0f})",
        "p-value": format_p(result.pvalue),
        "Effect size": f"Cohen's d = {(yes.mean() - no.mean()) / pooled_sd:.2f}",
    }


@st.cache_data
def run_anova(df):
    """One-way ANOVA: elogit across the three speaker groups."""
    order = ["native", "late", "foreign"]
    groups = [df.loc[df["speaker_cat"] == g, "elogit"] for g in order]
    result = stats.f_oneway(*groups)
    grand_mean = df["elogit"].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((df["elogit"] - grand_mean) ** 2).sum()
    df_between, df_within = len(groups) - 1, len(df) - len(groups)
    return {
        "Test": "One-way ANOVA",
        "Group sizes": "; ".join(f"{name} {len(g):,}" for name, g in zip(order, groups)),
        "Group means (elogit)": "; ".join(f"{name} {g.mean():.3f}" for name, g in zip(order, groups)),
        "Group SDs (elogit)": "; ".join(f"{name} {g.std():.3f}" for name, g in zip(order, groups)),
        "Test statistic": f"F = {result.statistic:,.1f} (df = {df_between}, {df_within:,})",
        "p-value": format_p(result.pvalue),
        "Effect size": f"eta squared = {ss_between / ss_total:.3f} "
                       f"({ss_between / ss_total:.1%} of score variation)",
    }


@st.cache_data
def run_correlation(df):
    """Pearson correlation: starting age vs. elogit, learners only."""
    learn = df[df["speaker_cat"] != "native"]
    result = stats.pearsonr(learn["Eng_start"], learn["elogit"])
    r = result.statistic
    return {
        "Test": "Pearson correlation",
        "Sample size": f"{len(learn):,} learners",
        "Test statistic": f"r = {r:.3f}",
        "p-value": format_p(result.pvalue),
        "Effect size": f"r squared = {r ** 2:.3f} ({r ** 2:.1%} of score variation)",
        "Check (Spearman rank correlation)": f"rho = {stats.spearmanr(learn['Eng_start'], learn['elogit']).statistic:.3f}",
    }


STAT_TESTS = [
    {
        "name": "t-test: does immersion lead to better scores?",
        "question": "Q2: Do non-native participants who experienced immersion score "
                    "better than non-native participants who did not?",
        "null": "Learners with some immersion and learners with no immersion have the "
                "same average grammar score (elogit).",
        "alternative": "The two groups have different average scores.",
        "why": "We compare the average of one numeric variable (`elogit`) between exactly "
               "**two independent groups** (learners who lived in an English-speaking "
               "country vs. those who did not), which is what a two-sample t-test does. "
               "Welch's version is used because it does not assume the two groups have "
               "the same spread. Only learners who were asked the immersion questions "
               "(`asked_immersion` = 1) are included, so blanks are not counted as 0.",
        "code": 'asked = data[(data["speaker_cat"] != "native") & (data["asked_immersion"] == 1)]\n'
                'yes = asked.loc[asked["Eng_country_yrs"] > 0, "elogit"]\n'
                'no = asked.loc[asked["Eng_country_yrs"] == 0, "elogit"]\n'
                "stats.ttest_ind(yes, no, equal_var=False)",
        "columns": ["speaker_cat", "asked_immersion", "Eng_country_yrs", "elogit"],
        "run": run_t_test,
    },
    {
        "name": "ANOVA: how do the speaker groups compare?",
        "question": "Q3: How do the speaker groups (native, late learners and foreign "
                    "speakers) compare?",
        "null": "Native speakers, late learners and foreign speakers all have the same "
                "average grammar score (elogit).",
        "alternative": "At least one group's average score is different.",
        "why": "We compare the average of one numeric variable (`elogit`) across **three "
               "groups**. Running several t-tests would raise the chance of a false "
               "positive, so a one-way ANOVA tests all three groups at once. The groups "
               "are large and their spreads are similar (standard deviations shown "
               "below), so the standard ANOVA is reliable here.",
        "code": 'groups = [data.loc[data["speaker_cat"] == g, "elogit"]\n'
                '          for g in ["native", "late", "foreign"]]\n'
                "stats.f_oneway(*groups)",
        "columns": ["speaker_cat", "elogit"],
        "run": run_anova,
    },
    {
        "name": "Correlation: does starting age affect the score?",
        "question": "Q1: Does the age you started learning English affect your grammar "
                    "score?",
        "null": "There is no linear relationship between the age a learner started "
                "learning English (`Eng_start`) and their grammar score (r = 0).",
        "alternative": "There is a linear relationship (r is not 0).",
        "why": "Both variables are **numeric**, and we want to know whether they move "
               "together, which is what a correlation test measures. Only learners are "
               "included, because every native speaker has `Eng_start` = 0, which would "
               "distort the relationship. Spearman's rank correlation is shown as a "
               "check, since it does not require a straight-line relationship.",
        "code": 'learners = data[data["speaker_cat"] != "native"]\n'
                'stats.pearsonr(learners["Eng_start"], learners["elogit"])',
        "columns": ["speaker_cat", "Eng_start", "elogit"],
        "run": run_correlation,
    },
]

# Run each test whose columns exist
for test in STAT_TESTS:
    missing = [c for c in test["columns"] if c not in data.columns]
    test["results"] = None if missing else test["run"](data)
    test["missing"] = missing

# Claude interprets every result in one batch through LangChain
if st.session_state.get("stats_interpretation") is None:
    prompts = []
    for test in STAT_TESTS:
        if test["results"] is None:
            continue
        results = "\n".join(f"- {k}: {v}" for k, v in test["results"].items())
        prompts.append(f"""
        You are a senior data scientist interpreting a statistical test for a student report.
        The data is a cleaned 50,000-participant sample of an online English grammar quiz.
        The score is elogit (higher is better). Learners = late + foreign speakers.

        Research question: {test['question']}
        Null hypothesis: {test['null']}
        Results:
        {results}

        Interpret the result in context in 3 to 4 sentences: say whether to reject the null
        hypothesis at alpha = {ALPHA}, how large the effect is in practical terms (use the
        effect size), what it means for the research question, and one limitation (for
        example, that the data is observational). Use only the numbers above. Plain text
        only, no markdown or headings.
        """)
    with st.spinner("Claude is interpreting the test results..."):
        st.session_state.stats_interpretation = ask_claude_many(prompts) if prompts else []

interpretations = iter(st.session_state.stats_interpretation)
for number, test in enumerate(STAT_TESTS, start=1):
    st.subheader(f"Test {number}. {test['name']}")
    if test["results"] is None:
        st.warning("Columns not found: " + ", ".join(f"`{c}`" for c in test["missing"]))
        continue
    st.markdown(f"**Research question:** {test['question']}")
    st.markdown(f"**Null hypothesis (H0):** {test['null']}  \n"
                f"**Alternative hypothesis (H1):** {test['alternative']}")
    st.markdown(f"**Why this test:** {test['why']}")
    st.code(test["code"], language="python")
    st.dataframe(pd.DataFrame(test["results"].items(), columns=["Result", "Value"]),
                 hide_index=True)
    st.markdown("**Interpretation (Claude via LangChain):**")
    st.write(next(interpretations, "No interpretation available."))


# ---------------------------------------------------------------------------
# Machine learning: a baseline Linear Regression that predicts the grammar
# score (elogit) from the participant's background. Follows the course
# workflow: split -> train -> predict on the test set -> score.
# Claude interprets the results through a LangChain chain
# (prompt template -> Claude -> structured output).
# ---------------------------------------------------------------------------
ML_TARGET = "elogit"
ML_TOP_N = 15  # keep the 15 most common first languages / countries, the rest become "Other"

# Numeric inputs: column -> what it measures
ML_NUMERIC = {
    "Eng_start": "Age started learning English (Q1)",
    "Eng_country_yrs": "Years lived in an English-speaking country (Q2)",
    "Lived_Eng_per": "Share of years since starting English spent in an English-speaking country (Q2, Q8)",
    "house_Eng": "Lived in an English-speaking household, 1 = yes (Q2)",
    "asked_immersion": "Was asked the immersion questions, 1 = yes (keeps the 0-filled blanks honest)",
    "age": "Age at the time of the quiz",
    "natlangs_count": "Number of native languages (Q5)",
    "primelangs_count": "Number of primary languages (Q5)",
    "countries_count": "Number of countries lived in (Q6)",
}
# Category inputs: column -> (reference group, what it measures)
ML_CATEGORICAL = {
    "speaker_cat": ("native", "Speaker group (Q3)"),
    "language_1": ("English", "First native language (Q4)"),
    "currcountry": ("United States", "Current country (Q6)"),
    "education": ("Less than HS", "Education level (Q7)"),
    "gender": ("female", "Gender"),
}

st.header("Machine Learning")
st.write(
    "A machine learning model learns from examples to **predict** a value. Here the "
    f"model predicts each participant's grammar score (`{ML_TARGET}`) from their language "
    "background. This is a **regression** problem, because the score is a number. "
    "**Linear Regression** is the baseline model: it fits one weight (coefficient) per "
    "input, so it is easy to read and gives a starting score for later models to beat."
)


@st.cache_data
def prepare_ml_data(df):
    """Build the model table: fill immersion blanks, group rare categories, keep model columns."""
    model_df = prepare_for_model(df)  # fills "not asked" immersion blanks with 0 on a copy
    for column in ["language_1", "currcountry"]:
        top = model_df[column].value_counts().index[:ML_TOP_N]
        model_df[column] = model_df[column].where(model_df[column].isin(top), "Other")
    model_df = model_df[list(ML_NUMERIC) + list(ML_CATEGORICAL) + [ML_TARGET]].dropna()
    model_df[list(ML_NUMERIC)] = model_df[list(ML_NUMERIC)].astype(float)
    model_df[list(ML_CATEGORICAL)] = model_df[list(ML_CATEGORICAL)].astype(str)
    return model_df


@st.cache_data
def train_linear_regression(model_df):
    """Split 80/20, train Linear Regression, and score it on the unseen test set."""
    X = model_df.drop(columns=ML_TARGET)
    y = model_df[ML_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Each category is compared with its reference group (if a file lacks it, use the most common value)
    references = [ref if ref in set(X_train[col]) else X_train[col].mode()[0]
                  for col, (ref, _) in ML_CATEGORICAL.items()]
    encoder = OneHotEncoder(drop=references, handle_unknown="ignore",
                            feature_name_combiner=lambda col, value: f"{col} = {value}")
    model = Pipeline([
        ("encode", ColumnTransformer([("categories", encoder, list(ML_CATEGORICAL))],
                                     remainder="passthrough", verbose_feature_names_out=False)),
        ("regression", LinearRegression()),
    ])
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    average_guess = [y_train.mean()] * len(y_test)
    metrics = pd.DataFrame({
        "Metric": ["R squared", "MAE", "RMSE"],
        "Training set": [r2_score(y_train, train_pred), mean_absolute_error(y_train, train_pred),
                         root_mean_squared_error(y_train, train_pred)],
        "Test set": [r2_score(y_test, test_pred), mean_absolute_error(y_test, test_pred),
                     root_mean_squared_error(y_test, test_pred)],
        "Reference: always guess the average (test set)": [
            r2_score(y_test, average_guess), mean_absolute_error(y_test, average_guess),
            root_mean_squared_error(y_test, average_guess)],
    })
    coefficients = pd.DataFrame({
        "Input": model["encode"].get_feature_names_out(),
        "Coefficient": model["regression"].coef_,
    }).sort_values("Coefficient", key=abs, ascending=False, ignore_index=True)
    return {
        "metrics": metrics,
        "coefficients": coefficients,
        "intercept": model["regression"].intercept_,
        "references": dict(zip(ML_CATEGORICAL, references)),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_actual": y_test.to_numpy(),
        "test_predicted": test_pred,
    }


# LangChain: a prompt template piped into Claude with a structured-output parser.
class ModelInterpretation(BaseModel):
    """Claude's interpretation of the Linear Regression results, one field per report part."""
    performance: str = Field(description="2-3 sentences: how well the model predicts on the test "
                                         "set, using R squared, MAE and RMSE, compared with the "
                                         "always-guess-the-average reference and the training set.")
    key_inputs: list[str] = Field(description="4-5 short sentences, each about one input that "
                                              "matters most: its coefficient and what it means.")
    predicted_vs_actual_chart: str = Field(description="1-2 sentences interpreting the "
                                                       "predicted-vs-actual scatter plot.")
    coefficient_chart: str = Field(description="1-2 sentences interpreting the coefficient bar chart.")
    research_questions: str = Field(description="2-3 sentences: what the model says about the "
                                                "research questions (starting age, immersion, "
                                                "speaker group, native language, country, education).")
    limitations: str = Field(description="1-2 sentences: limitations of this linear model and why "
                                         "a more flexible model may do better.")


ml_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior data scientist interpreting a machine learning model for a student "
     "data science report. Use only the numbers you are given; do not invent any. Write in "
     "plain text, with no markdown."),
    ("human",
     "The data is a cleaned sample of an online English grammar quiz. The model is a "
     "Linear Regression that predicts the grammar score elogit (higher is better) from each "
     "participant's background. It was trained on {train_rows} rows and tested on "
     "{test_rows} unseen rows.\n\n"
     "Inputs and what they measure:\n{inputs}\n\n"
     "Category inputs are compared with these reference groups: {references}. A category "
     "coefficient is the score difference from its reference group; a numeric coefficient "
     "is the change in score for one more unit, holding the other inputs constant. "
     "Intercept: {intercept:.3f}.\n\n"
     "Metrics:\n{metrics}\n\n"
     "Coefficients (sorted by size):\n{coefficients}\n\n"
     "The two charts in the report are attached as images: first, a scatter plot of "
     "predicted vs. actual scores on the test set, with a dashed diagonal line for perfect "
     "predictions; second, a bar chart of the 20 largest coefficients. Describe what you "
     "see in them.\n\n"
     "Research questions: Q1 starting age, Q2 immersion, Q3 speaker groups, Q4 native "
     "language, Q5 number of languages, Q6 country, Q7 education, Q8 amount of immersion."),
    MessagesPlaceholder("charts"),
])


# method="json_schema": Claude answers in JSON that matches the class (forced tool
# calling, LangChain's default, is not supported on claude-opus-5-5)
ml_chain = ml_prompt | llm.with_structured_output(ModelInterpretation, method="json_schema")

st.subheader("Linear Regression (baseline model)")
needed = list(ML_NUMERIC) + list(ML_CATEGORICAL) + [ML_TARGET]
missing_ml = [c for c in needed if c not in data.columns]
if missing_ml:
    st.warning("Columns not found: " + ", ".join(f"`{c}`" for c in missing_ml))
else:
    model_data = prepare_ml_data(data)
    lr = train_linear_regression(model_data)

    # 1. Setup
    st.markdown(
        f"**Target:** `{ML_TARGET}`  \n"
        f"**Split:** 80% training ({lr['train_rows']:,} rows) and 20% test "
        f"({lr['test_rows']:,} rows the model never sees while training), `random_state=42`.  \n"
        "**Preparation:** `prepare_for_model()` fills the immersion blanks for people who were "
        "not asked with 0, and `asked_immersion` tells the model which zeros mean "
        f"\"not asked\". The {ML_TOP_N} most common first languages and countries are kept; the "
        "rest are grouped as \"Other\". Category inputs are turned into yes/no (one-hot) columns."
    )
    inputs_table = pd.DataFrame(
        [(col, "Number", "-", what) for col, what in ML_NUMERIC.items()]
        + [(col, "Category", lr["references"][col], what)
           for col, (_, what) in ML_CATEGORICAL.items()],
        columns=["Input", "Type", "Reference group", "What it measures"],
    )
    st.dataframe(inputs_table, hide_index=True)
    st.code(
        'X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n'
        'model = Pipeline([\n'
        '    ("encode", ColumnTransformer([("categories", OneHotEncoder(drop=references), categories)],\n'
        '                                 remainder="passthrough")),\n'
        '    ("regression", LinearRegression()),\n'
        '])\n'
        'model.fit(X_train, y_train)\n'
        'test_pred = model.predict(X_test)',
        language="python",
    )

    # 2. Results
    st.markdown("**Results**")
    st.dataframe(lr["metrics"].style.format(precision=3), hide_index=True)
    st.caption(
        "R squared: share of score variation the model explains (1 = perfect). "
        "MAE: average size of a prediction error, in elogit points. "
        "RMSE: like MAE, but large errors count more. "
        "Similar training and test results mean the model is not overfitting."
    )

    # Charts (built first so they can also be sent to Claude)
    fig_pred, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(lr["test_actual"], lr["test_predicted"], alpha=0.1, s=6)
    low = min(lr["test_actual"].min(), lr["test_predicted"].min())
    high = max(lr["test_actual"].max(), lr["test_predicted"].max())
    ax.plot([low, high], [low, high], color="crimson", linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual score (elogit)")
    ax.set_ylabel("Predicted score (elogit)")
    ax.legend()

    top = lr["coefficients"].head(20).iloc[::-1]
    fig_coef, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["Input"], top["Coefficient"],
            color=["#2a7ab9" if c > 0 else "#d1495b" for c in top["Coefficient"]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in predicted score (elogit)")
    fig_coef.tight_layout()

    # Claude interprets the results and both charts (once per data source)
    if st.session_state.get("ml_interpretation") is None:
        with st.spinner("Claude is interpreting the model results..."):
            try:
                st.session_state.ml_interpretation = ml_chain.invoke({
                    "train_rows": f"{lr['train_rows']:,}",
                    "test_rows": f"{lr['test_rows']:,}",
                    "inputs": "\n".join(f"- {c}: {w}" for c, w in ML_NUMERIC.items())
                              + "\n" + "\n".join(f"- {c}: {w}" for c, (_, w) in ML_CATEGORICAL.items()),
                    "references": ", ".join(f"{c} = {r}" for c, r in lr["references"].items()),
                    "intercept": lr["intercept"],
                    "metrics": lr["metrics"].round(3).to_string(index=False),
                    "coefficients": lr["coefficients"].round(3).to_string(index=False),
                    "charts": [HumanMessage(content=[figure_to_image(fig_pred),
                                                     figure_to_image(fig_coef)])],
                })
            except Exception as error:
                st.session_state.ml_interpretation = f"Claude could not interpret the results: {error}"
    ml_ai = st.session_state.ml_interpretation
    has_ai = isinstance(ml_ai, ModelInterpretation)
    if has_ai:
        st.markdown(f"**Interpretation (Claude via LangChain):** {ml_ai.performance}")
    else:
        st.warning(ml_ai or "Claude declined to interpret the model results.")

    # 3. Predicted vs. actual
    st.markdown("**Predicted vs. actual scores (test set)**")
    st.pyplot(fig_pred)
    plt.close(fig_pred)
    st.caption("Each dot is one test-set participant. Dots on the dashed line were predicted exactly.")
    if has_ai:
        st.write(ml_ai.predicted_vs_actual_chart)

    # 4. Coefficients
    st.markdown("**What the model learned: the 20 largest coefficients**")
    st.pyplot(fig_coef)
    plt.close(fig_coef)
    st.caption(
        "Blue raises the predicted score, red lowers it. A category's bar is its difference from "
        "the reference group; a number's bar is the change for one more unit (for example, one "
        "more year of starting age), with the other inputs held constant."
    )
    # Number bars are per unit, so a small per-year effect like starting age can be left
    # off the top 20 even though it adds up over the years people actually differ by.
    coef_table = lr["coefficients"].set_index("Input")["Coefficient"]
    if "Eng_start" in coef_table.index:
        per_year = coef_table["Eng_start"]
        rank = list(lr["coefficients"]["Input"]).index("Eng_start") + 1
        shown = "is" if rank <= 20 else "is not"
        st.caption(
            "Because number bars are per unit, small per-unit effects can hide large real ones: "
            f"starting age (`Eng_start`, {per_year:+.3f} per year) {shown} in the top 20 "
            f"(it ranks {rank} of {len(coef_table)}), but starting 10 years later changes the "
            f"predicted score by about {10 * per_year:+.2f}, and starting at 20 instead of 1 by "
            f"about {19 * per_year:+.2f}."
        )
    if has_ai:
        st.write(ml_ai.coefficient_chart)
    with st.expander("All coefficients"):
        st.dataframe(lr["coefficients"].style.format({"Coefficient": "{:.3f}"}), hide_index=True)

    # 5. Claude's interpretation for the research questions
    if has_ai:
        st.markdown("**Key inputs (Claude via LangChain):**")
        st.markdown("\n".join(f"- {point}" for point in ml_ai.key_inputs))
        st.markdown(f"**What this means for the research questions:** {ml_ai.research_questions}")
        st.markdown(f"**Limitations:** {ml_ai.limitations}")


# ---------------------------------------------------------------------------
# Advanced model: Random Forest, trained on the same rows, inputs and 80/20
# split as the Linear Regression so the two can be compared fairly.
# Claude compares the two models through a second LangChain chain.
# ---------------------------------------------------------------------------
RF_TREES = 200
RF_MIN_LEAF = 20  # each prediction averages at least 20 training participants
IMMERSION_AMOUNTS = ["Eng_country_yrs", "Lived_Eng_per", "house_Eng"]


@st.cache_data
def train_random_forest(model_df):
    """Split 80/20 (same split as Linear Regression), train a Random Forest, and score it."""
    X = model_df.drop(columns=ML_TARGET)
    y = model_df[ML_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Trees don't need a reference group, so every category gets its own yes/no column
    model = Pipeline([
        ("encode", ColumnTransformer(
            [("categories", OneHotEncoder(handle_unknown="ignore"), list(ML_CATEGORICAL))],
            remainder="passthrough", verbose_feature_names_out=False)),
        ("forest", RandomForestRegressor(n_estimators=RF_TREES, min_samples_leaf=RF_MIN_LEAF,
                                         max_features=0.5, n_jobs=-1, random_state=42)),
    ])
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    # Permutation importance: shuffle one input at a time on the test set and
    # measure how much R squared drops. Works on the original 14 inputs, so a
    # category like language_1 gets one score instead of one per language.
    importance = permutation_importance(model, X_test, y_test, n_repeats=5,
                                        random_state=42, n_jobs=-1)
    importances = pd.DataFrame({
        "Input": X_test.columns,
        "Importance (drop in R squared)": importance.importances_mean,
    }).sort_values("Importance (drop in R squared)", ascending=False, ignore_index=True)

    # Two extra checks, using the same shuffle-and-score idea:
    # (a) shuffle Eng_start only among learners, so natives keep their 0. This shows how much
    #     starting age matters among learners, not just for telling natives from learners.
    # (b) shuffle the three overlapping immersion inputs together, so the forest can't
    #     swap one for another.
    rng = np.random.default_rng(42)
    base_r2 = r2_score(y_test, test_pred)
    is_learner = (X_test["speaker_cat"] != "native").to_numpy()

    def shuffled_drop(columns, rows):
        drops = []
        for _ in range(5):
            shuffled = X_test.copy()
            for column in columns:
                values = shuffled[column].to_numpy().copy()
                values[rows] = rng.permutation(values[rows])
                shuffled[column] = values
            drops.append(base_r2 - r2_score(y_test, model.predict(shuffled)))
        return float(np.mean(drops))

    start_among_learners = shuffled_drop(["Eng_start"], is_learner)
    immersion_together = shuffled_drop(IMMERSION_AMOUNTS, np.ones(len(X_test), dtype=bool))

    return {
        "train_scores": [r2_score(y_train, train_pred), mean_absolute_error(y_train, train_pred),
                         root_mean_squared_error(y_train, train_pred)],
        "test_scores": [r2_score(y_test, test_pred), mean_absolute_error(y_test, test_pred),
                        root_mean_squared_error(y_test, test_pred)],
        "importances": importances,
        "test_actual": y_test.to_numpy(),
        "test_predicted": test_pred,
        "test_start_age": X_test["Eng_start"].to_numpy(),
        "test_is_learner": is_learner,
        "start_among_learners": start_among_learners,
        "immersion_together": immersion_together,
    }


class ForestInterpretation(BaseModel):
    """Claude's comparison of the Random Forest with the Linear Regression baseline."""
    comparison: str = Field(description="2-3 sentences: which model predicts better on the test set "
                                        "and by how much (R squared, MAE, RMSE), and whether the "
                                        "Random Forest overfits (training vs. test).")
    predicted_vs_actual_chart: str = Field(description="1-2 sentences interpreting the Random Forest "
                                                       "predicted-vs-actual scatter plot.")
    importance_chart: str = Field(description="1-2 sentences interpreting the permutation importance "
                                              "bar chart: which inputs the forest relies on most.")
    starting_age_chart: str = Field(description="2 sentences interpreting the starting-age chart: "
                                                "how well each model follows the actual average score "
                                                "by starting age.")
    research_questions: str = Field(description="2-3 sentences: what the Random Forest adds to the "
                                                "research questions, especially Q1 starting age.")
    limitations: str = Field(description="1-2 sentences: limitations of the Random Forest "
                                         "(for example, it shows which inputs matter but not "
                                         "the direction, and the data is observational).")


rf_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior data scientist comparing two machine learning models for a student "
     "data science report. Use only the numbers you are given; do not invent any. Write in "
     "plain text, with no markdown."),
    ("human",
     "The data is a cleaned sample of an online English grammar quiz. Both models predict the "
     "grammar score elogit (higher is better) from the same inputs, trained on the same "
     "{train_rows} rows and tested on the same {test_rows} unseen rows. The baseline is a "
     "Linear Regression. The advanced model is a Random Forest with {trees} trees, at least "
     "{min_leaf} participants per leaf, and half of the inputs considered at each split.\n\n"
     "Inputs:\n{inputs}\n\n"
     "Metrics (both models, plus always guessing the training average):\n{metrics}\n\n"
     "Random Forest permutation importance (how much test R squared drops when one input is "
     "shuffled):\n{importances}\n\n"
     "Extra importance checks (read the chart with these in mind): every native speaker has "
     "Eng_start = 0, so part of Eng_start's importance comes from telling natives apart from "
     "learners. Shuffling Eng_start only among learners drops R squared by "
     "{start_among_learners:.4f}. The immersion inputs Eng_country_yrs, Lived_Eng_per and "
     "house_Eng overlap, so each looks small alone; shuffled together they drop R squared by "
     "{immersion_together:.4f}.\n\n"
     "Average score by starting age, learners in the test set (ages with 30+ learners):\n"
     "{by_age}\n\n"
     "Three charts are attached as images: first, Random Forest predicted vs. actual scores on "
     "the test set with a dashed line for perfect predictions; second, the permutation "
     "importance bar chart; third, the average actual score by starting age for learners, "
     "with the average predictions of both models. Describe what you see in them.\n\n"
     "Research questions: Q1 starting age, Q2 immersion, Q3 speaker groups, Q4 native "
     "language, Q5 number of languages, Q6 country, Q7 education, Q8 amount of immersion."),
    MessagesPlaceholder("charts"),
])
rf_chain = rf_prompt | llm.with_structured_output(ForestInterpretation, method="json_schema")

if not missing_ml:
    st.subheader("Random Forest (advanced model)")
    st.write(
        "A **Random Forest** builds many decision trees, each on a random sample of the "
        "training rows and a random half of the inputs, and averages their predictions. "
        "Unlike Linear Regression, it does not have to draw one straight line: it can follow "
        "curves, such as scores staying level for early starters and then dropping, and "
        "combinations of inputs, such as starting age mattering differently by native language."
    )
    rf = train_random_forest(model_data)
    same_split = len(rf["test_actual"]) == len(lr["test_actual"]) and \
        (rf["test_actual"] == lr["test_actual"]).all()

    # 1. Setup
    st.markdown(
        f"**Same setup as the baseline:** the same {lr['train_rows']:,} training and "
        f"{lr['test_rows']:,} test rows, the same inputs and the same preparation, so any "
        "difference in the scores comes from the model.  \n"
        f"**Settings:** {RF_TREES} trees; every leaf holds at least {RF_MIN_LEAF} participants, "
        "so a tree can't memorize single people; each split considers a random half of the "
        "inputs (`max_features=0.5`), so the trees differ from each other."
    )
    st.code(
        'model = Pipeline([\n'
        '    ("encode", ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categories)],\n'
        '                                 remainder="passthrough")),\n'
        f'    ("forest", RandomForestRegressor(n_estimators={RF_TREES}, min_samples_leaf={RF_MIN_LEAF},\n'
        '                                     max_features=0.5, random_state=42)),\n'
        '])\n'
        'model.fit(X_train, y_train)\n'
        'test_pred = model.predict(X_test)',
        language="python",
    )
    if not same_split:
        st.warning("The Random Forest test set does not match the Linear Regression test set.")

    # 2. Comparison table
    st.markdown("**Results: Linear Regression vs. Random Forest**")
    lr_metrics = lr["metrics"].set_index("Metric")
    comparison = pd.DataFrame({
        "Metric": ["R squared", "MAE", "RMSE"],
        "Linear Regression (training)": lr_metrics["Training set"].to_numpy(),
        "Linear Regression (test)": lr_metrics["Test set"].to_numpy(),
        "Random Forest (training)": rf["train_scores"],
        "Random Forest (test)": rf["test_scores"],
        "Always guess the average (test)":
            lr_metrics["Reference: always guess the average (test set)"].to_numpy(),
    })
    st.dataframe(comparison.style.format(precision=3), hide_index=True)
    rf_r2, lr_r2 = rf["test_scores"][0], lr_metrics.loc["R squared", "Test set"]
    st.caption(
        f"Test R squared goes from {lr_r2:.3f} to {rf_r2:.3f}. The test set is what counts: "
        "it is data neither model saw while training. A training score well above the test "
        "score means the model learned some patterns that don't carry over to new people."
    )

    # Charts (built first so they can also be sent to Claude)
    fig_rf_pred, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(rf["test_actual"], rf["test_predicted"], alpha=0.1, s=6, color="#2e8b57")
    low = min(rf["test_actual"].min(), rf["test_predicted"].min())
    high = max(rf["test_actual"].max(), rf["test_predicted"].max())
    ax.plot([low, high], [low, high], color="crimson", linestyle="--", label="Perfect prediction")
    ax.set_title("Random Forest: Predicted vs. Actual (test set)")
    ax.set_xlabel("Actual score (elogit)")
    ax.set_ylabel("Predicted score (elogit)")
    ax.legend()

    imp = rf["importances"].iloc[::-1]
    fig_rf_imp, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp["Input"], imp["Importance (drop in R squared)"], color="#2e8b57")
    ax.set_title("Random Forest: Which Inputs Matter Most")
    ax.set_xlabel("Drop in test R squared when the input is shuffled")
    fig_rf_imp.tight_layout()

    by_age = pd.DataFrame({
        "Eng_start": rf["test_start_age"],
        "Actual": rf["test_actual"],
        "Linear Regression": lr["test_predicted"],
        "Random Forest": rf["test_predicted"],
    })[rf["test_is_learner"]].groupby("Eng_start").agg(
        learners=("Actual", "size"), actual=("Actual", "mean"),
        linear=("Linear Regression", "mean"), forest=("Random Forest", "mean"))
    by_age = by_age[by_age["learners"] >= 30]
    fig_rf_age, ax = plt.subplots(figsize=(10, 6))
    ax.plot(by_age.index, by_age["actual"], color="black", linewidth=2.5, marker="o",
            markersize=4, label="Actual average")
    ax.plot(by_age.index, by_age["linear"], color="#2a7ab9", linestyle="--", linewidth=2,
            label="Linear Regression (average prediction)")
    ax.plot(by_age.index, by_age["forest"], color="#2e8b57", linewidth=2,
            label="Random Forest (average prediction)")
    ax.set_title("Average Score by Starting Age: Actual vs. Both Models (learners, test set)")
    ax.set_xlabel("Age started learning English (Eng_start)")
    ax.set_ylabel("Average grammar score (elogit)")
    ax.legend()
    fig_rf_age.tight_layout()

    # Claude compares the two models and interprets the three charts (once per data source)
    if st.session_state.get("rf_interpretation") is None:
        with st.spinner("Claude is comparing the two models..."):
            try:
                st.session_state.rf_interpretation = rf_chain.invoke({
                    "train_rows": f"{lr['train_rows']:,}",
                    "test_rows": f"{lr['test_rows']:,}",
                    "trees": RF_TREES,
                    "min_leaf": RF_MIN_LEAF,
                    "inputs": "\n".join(f"- {c}: {w}" for c, w in ML_NUMERIC.items())
                              + "\n" + "\n".join(f"- {c}: {w}" for c, (_, w) in ML_CATEGORICAL.items()),
                    "metrics": comparison.round(3).to_string(index=False),
                    "importances": rf["importances"].round(4).to_string(index=False),
                    "start_among_learners": rf["start_among_learners"],
                    "immersion_together": rf["immersion_together"],
                    "by_age": by_age.round(3).to_string(),
                    "charts": [HumanMessage(content=[figure_to_image(fig_rf_pred),
                                                     figure_to_image(fig_rf_imp),
                                                     figure_to_image(fig_rf_age)])],
                })
            except Exception as error:
                st.session_state.rf_interpretation = f"Claude could not interpret the results: {error}"
    rf_ai = st.session_state.rf_interpretation
    has_rf_ai = isinstance(rf_ai, ForestInterpretation)
    if has_rf_ai:
        st.markdown(f"**Interpretation (Claude via LangChain):** {rf_ai.comparison}")
    else:
        st.warning(rf_ai or "Claude declined to interpret the model results.")

    # 3. Predicted vs. actual
    st.markdown("**Predicted vs. actual scores (test set)**")
    st.pyplot(fig_rf_pred)
    plt.close(fig_rf_pred)
    st.caption("Each dot is one test-set participant. Dots on the dashed line were predicted exactly.")
    if has_rf_ai:
        st.write(rf_ai.predicted_vs_actual_chart)

    # 4. Feature importance
    st.markdown("**What the model relies on: permutation importance**")
    st.pyplot(fig_rf_imp)
    plt.close(fig_rf_imp)
    st.caption(
        "Each input is shuffled on the test set, one at a time, breaking its link to the score. "
        "The bar is how much R squared drops: a long bar means the model depends on that input. "
        "Unlike a coefficient, it shows how much an input matters, not whether it raises or "
        "lowers the score."
    )
    eng_start_importance = rf["importances"].set_index("Input").loc[
        "Eng_start", "Importance (drop in R squared)"]
    st.markdown(
        "**Reading this chart with care.** Two inputs overlap with others, which changes "
        "how their bars should be read:\n"
        f"- **Starting age** ({eng_start_importance:.3f}) partly just tells natives apart from "
        "learners, because every native has `Eng_start` = 0. Shuffling it **only among "
        f"learners** (natives keep their 0) drops R squared by **{rf['start_among_learners']:.3f}**. "
        "Starting age still matters for learners, but much less than the bar suggests.\n"
        "- **Immersion** is measured three overlapping ways (`Eng_country_yrs`, "
        "`Lived_Eng_per`, `house_Eng`), so the forest can use one in place of another and "
        "each bar looks small. Shuffled **together**, they drop R squared by "
        f"**{rf['immersion_together']:.3f}**, about as much as starting age among learners. "
        "This agrees with the t-test, which found a clear immersion effect."
    )
    if has_rf_ai:
        st.write(rf_ai.importance_chart)
    with st.expander("All importances"):
        st.dataframe(rf["importances"].style.format({"Importance (drop in R squared)": "{:.4f}"}),
                     hide_index=True)

    # 5. Starting age: does either model follow the real pattern?
    st.markdown("**Starting age: actual scores vs. both models' predictions (learners)**")
    st.pyplot(fig_rf_age)
    plt.close(fig_rf_age)
    st.caption(
        "For learners in the test set, the black line is the real average score at each "
        "starting age, and the other two lines are each model's average prediction for the "
        "same people. Only ages with 30 or more learners in the test set are shown. "
        "The closer a line follows the black one, the better that model captures how "
        "starting age relates to the score."
    )
    if has_rf_ai:
        st.write(rf_ai.starting_age_chart)

    # 6. Claude's interpretation for the research questions
    if has_rf_ai:
        st.markdown(f"**What this means for the research questions:** {rf_ai.research_questions}")
        st.markdown(f"**Limitations:** {rf_ai.limitations}")