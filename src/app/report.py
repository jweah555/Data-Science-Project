import json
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
# Cap Lived_Eng_per: it is a share of time (0 to 1), so values above 1 are
# capped. They come from people reporting more years in an English-speaking
# country than years since they started learning English.
# ---------------------------------------------------------------------------
LIVED_ENG_PER_CAP = 1.0


@st.cache_data
def cap_lived_eng_per(df):
    s = df.copy()
    s["Lived_Eng_per"] = s["Lived_Eng_per"].clip(upper=LIVED_ENG_PER_CAP)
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
    lived_capped = cap_lived_eng_per(type_fixed)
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
        "still have a blank `Lived_Eng_per`, so `asked_immersion` follows "
        "`Eng_country_yrs`, not `Lived_Eng_per`."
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

    # --- Step 16: cap Lived_Eng_per ---------------------------------------
    st.subheader("Step 16: Cap Lived_Eng_per at 1.0")
    lived_before = type_fixed["Lived_Eng_per"]
    over_cap = lived_before > LIVED_ENG_PER_CAP
    st.write(
        "`Lived_Eng_per` is the share of a participant's English-learning years "
        "spent living in an English-speaking country, so it should run from 0 "
        f"(never) to 1 (the whole time). **{over_cap.sum():,}** participants have a "
        f"value above 1, up to **{lived_before.max():.2f}**, which is impossible "
        "for a share of time. These values are capped at 1.0."
    )
    st.code(f'df["Lived_Eng_per"] = df["Lived_Eng_per"].clip(upper={LIVED_ENG_PER_CAP})',
            language="python")
    st.markdown(
        "**Why values go above 1:** `Lived_Eng_per` is calculated as "
        "`Eng_country_yrs ÷ (age − Eng_start)`, meaning years in an English-speaking "
        "country divided by years since starting English. These participants "
        "reported more years in the country than years since they started learning "
        "English, most likely by counting time they lived there before they began "
        "learning. They were immersed for their whole learning period, so 1.0 is "
        "the honest value. `clip(upper=1.0)` changes only values above 1.0, and "
        "leaves every other value, including blanks, as it was."
    )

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
        "\"some\". Values above 1 were outside that range before and are still "
        "outside it after capping, so the cap does not change Step 9b."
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

st.write(data.describe(include="all").transpose())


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
# Chosen plots: 7 of Claude's suggestions, picked so each one answers a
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
    {"plot_type": "boxplot",
     "columns": ["Ebonics", "elogit"],
     "reason": "Q9: How do Ebonics speakers score compared to non-Ebonics speakers? "
               "Native speakers only."},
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
# ---------------------------------------------------------------------------
st.subheader("Data Visualization")

learners = data[data["speaker_cat"] != "native"] if "speaker_cat" in data.columns else data
speaker_order = ([c for c in ["native", "late", "foreign"] if c in data["speaker_cat"].unique()]
                 if "speaker_cat" in data.columns else None)


def has_columns(*columns):
    """Show a warning and return False if any column is missing from data."""
    missing = [c for c in columns if c not in data.columns]
    if missing:
        st.warning("Columns not found: " + ", ".join(f"`{c}`" for c in missing))
    return not missing


def show_plot(number, title):
    """Write a plot's heading and its reason from EDA_PLOTS."""
    st.markdown(f"**{number}. {title}**")
    st.caption(EDA_PLOTS[number - 1]["reason"])


# --- Plot 1: correlation heatmap ---------------------------------------------
show_plot(1, "Correlation between numeric variables")
numeric = data.select_dtypes("number").drop(columns=["id"], errors="ignore")
if numeric.shape[1] >= 2:
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(numeric.astype(float).corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Blank immersion values (not asked) are left out of each pair, "
               "not counted as 0. The blank squares between `asked_immersion` and "
               "the immersion columns are expected: everyone with an immersion "
               "value has `asked_immersion` = 1, so there is no variation to correlate.")
else:
    st.warning("Not enough numeric columns for a heatmap.")

# --- Plot 2: starting age vs. score -----------------------------------------
show_plot(2, "Starting age vs. grammar score")
if has_columns("Eng_start", "elogit", "speaker_cat"):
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
    st.pyplot(fig)
    plt.close(fig)

# --- Plot 3: speaker groups -------------------------------------------------
show_plot(3, "Scores by speaker group")
if has_columns("speaker_cat", "elogit"):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(x="speaker_cat", y="elogit", data=data, order=speaker_order,
                   ax=ax, cut=0)
    ax.set_title("Grammar Score Distribution by Speaker Group")
    ax.set_xlabel("Speaker group (speaker_cat)")
    ax.set_ylabel("Grammar score (elogit)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --- Plot 4: amount of immersion --------------------------------------------
show_plot(4, "Little, some and a lot of immersion")
if has_columns("Eng_little", "elogit", "speaker_cat"):
    immersion_order = ["little", "some", "lot"]
    immersion = learners[learners["Eng_little"].isin(immersion_order)]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.pointplot(x="Eng_little", y="elogit", data=immersion,
                  order=immersion_order, errorbar=("ci", 95), ax=ax)
    ax.set_title("Average Grammar Score by Amount of Immersion (learners)")
    ax.set_xlabel("Time spent in an English-speaking country (Eng_little)")
    ax.set_ylabel("Average grammar score (elogit), 95% CI")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    counts = immersion["Eng_little"].value_counts().reindex(immersion_order)
    st.caption("People per group: " + ", ".join(
        f"{g} {n:,}" for g, n in counts.items()) + ". Natives (`monoeng`, "
        "`bileng`) and `unclassified` learners are left out.")

# --- Plot 5: education ------------------------------------------------------
show_plot(5, "Scores by education level")
if has_columns("education", "elogit", "speaker_cat"):
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(x="education", y="elogit", hue="speaker_cat", data=data,
                hue_order=speaker_order, fliersize=1, ax=ax)
    ax.set_title("Grammar Score by Education Level and Speaker Group")
    ax.set_xlabel("Education")
    ax.set_ylabel("Grammar score (elogit)")
    ax.legend(title="Speaker group")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --- Plot 6: native language ------------------------------------------------
show_plot(6, "Scores by native language")
if has_columns("language_1", "elogit", "speaker_cat"):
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
    st.pyplot(fig)
    plt.close(fig)
    st.caption("`language_1` is the first native language alphabetically. "
               "`Unknown`, `Other` and `English` are left out.")

# --- Plot 7: Ebonics --------------------------------------------------------
show_plot(7, "Ebonics vs. non-Ebonics speakers")
if has_columns("Ebonics", "elogit", "speaker_cat"):
    ebonics = data[(data["speaker_cat"] == "native") & data["Ebonics"].notna()].copy()
    ebonics["Ebonics"] = ebonics["Ebonics"].map({0: "No", 1: "Yes"})
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(x="Ebonics", y="elogit", data=ebonics, order=["No", "Yes"],
                fliersize=1, ax=ax)
    ax.set_title("Grammar Score by Ebonics (native speakers)")
    ax.set_xlabel("Speaks Ebonics")
    ax.set_ylabel("Grammar score (elogit)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    counts = ebonics["Ebonics"].value_counts()
    st.caption(f"No: {counts.get('No', 0):,} people, Yes: {counts.get('Yes', 0):,} people. "
               "The Yes group is small, so treat this comparison with caution.")