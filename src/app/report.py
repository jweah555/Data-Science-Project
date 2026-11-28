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
    # pd.to_numeric handles Ebonics, which is stored as text ("0" / "1")
    s[YES_NO_COLUMNS] = s[YES_NO_COLUMNS].apply(pd.to_numeric).astype("Int64")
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
# Missing values: fill blanks in Eng_little
# ---------------------------------------------------------------------------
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
    return s.copy()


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

    sampled, rows_before, rows_after_dedup = clean_data(raw_data)
    tidied = tidy_columns(sampled)
    educated = normalize_education(tidied)
    yes_no_fixed = normalize_yes_no(educated)
    no_questions = drop_question_columns(yes_no_fixed)
    no_tests = drop_tests_column(no_questions)
    eng_filled = fill_eng_little(no_tests)
    dated = combine_datetime(eng_filled)
    countries_grouped = group_rare_countries(dated)
    data = split_languages(countries_grouped)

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
    st.write(f"Columns went from **{sampled.shape[1]}** to **{data.shape[1]}**.")

    st.subheader("Step 4: Store id as a whole number")
    st.code('s["id"] = s["id"].astype(int)', language="python")
    st.write(f"`id` was stored as a decimal (`{sampled['id'].dtype}`, e.g. "
             f"`{sampled['id'].iloc[0]}`) and is now a whole number "
             f"(`{data['id'].dtype}`, e.g. `{data['id'].iloc[0]}`). Checked first: "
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
                      "New level": data["education"]})
        .value_counts(dropna=False)
        .rename("Participants")
        .reset_index()
        .sort_values(["New level", "Participants"], ascending=[True, False])
    )
    st.dataframe(mapping, hide_index=True)

    unmapped = int(data["education"].isna().sum() - tidied["education"].isna().sum())
    if unmapped:
        st.warning(f"{unmapped:,} answers did not match any level and are now blank.")
    else:
        st.write("Every answer matched a level; no answers were lost.")

    st.write("Participants per education level after normalizing:")
    st.dataframe(data["education"].value_counts(sort=False).rename("Participants"))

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
        '    df[["house_Eng", "Ebonics"]].apply(pd.to_numeric).astype("Int64")\n'
        ")",
        language="python",
    )

    def describe_values(col):
        values = sorted(col.dropna().unique(), key=lambda v: float(v))
        shown = " / ".join(f'"{v}"' if isinstance(v, str) else str(v) for v in values)
        return f"{shown} ({col.dtype})"

    yes_no = pd.DataFrame({
        "Column": YES_NO_COLUMNS,
        "Before": [describe_values(educated[c]) for c in YES_NO_COLUMNS],
        "After": [describe_values(data[c]) for c in YES_NO_COLUMNS],
        "Blank (<NA>)": [f"{data[c].isna().sum():,}" for c in YES_NO_COLUMNS],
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

    # --- Step 9: Eng_little missing values --------------------------------
    st.subheader("Step 9: Fill blanks in Eng_little")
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

    # --- Step 11: rare countries -----------------------------------------
    st.subheader("Step 11: Group rare countries as \"Other\"")
    country_counts = dated["currcountry"].value_counts()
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
        f"**{data['currcountry'].nunique()}** (including \"Other\"). "
        f"**{data['currcountry'].isna().sum():,}** participants left `currcountry` "
        "blank; they stay blank and are not counted as \"Other\"."
    )
    st.dataframe(data["currcountry"].value_counts().head(10).rename("Participants"))

    # --- Step 12: languages ------------------------------------------------
    st.subheader("Step 12: Normalize languages into separate columns")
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
        'df["natlangs_count"] = natlangs.str.len()',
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
"""
    )

    lang_rows = []
    for column, names in LANGUAGE_COLUMNS.items():
        raw = countries_grouped[column].str.strip(" ,").str.split(r"\s*,\s*",
                                                                   regex=True).explode()
        cleaned = data[names].stack()
        count = data[f"{column}_count"]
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

    over = {c: int((data[f"{c}_count"] > MAX_LANGUAGES).sum()) for c in LANGUAGE_COLUMNS}
    st.caption(
        f"Participants who listed more than {MAX_LANGUAGES} languages "
        f"({over['natlangs']:,} for natlangs, {over['primelangs']:,} for primelangs) "
        f"keep only the first {MAX_LANGUAGES} in alphabetical order, so a language "
        "they listed may not appear in the columns. Their `_count` column still "
        "shows the full number, and the original text columns are kept."
    )

    st.write("Example rows:")
    example_rows = data[data["natlangs_count"] >= 2].head(5)
    st.dataframe(
        example_rows[["natlangs", *LANGUAGE_COLUMNS["natlangs"], "natlangs_count",
                      "primelangs", *LANGUAGE_COLUMNS["primelangs"],
                      "primelangs_count"]],
        hide_index=True,
    )

    low_effort = int((data["elogit"] < 0).sum()) if "elogit" in data.columns else 0
    st.caption(f"Not applied: removing low-effort responses (`elogit < 0`, under "
               f"50% correct) would remove {low_effort:,} more participants.")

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

    st.write("First rows of the cleaned sample:")
    st.dataframe(data.head())