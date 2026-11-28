import pandas as pd


# ---------------------------------------------------------------------------
# Load clean data: restore formats a CSV can't store
# ---------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path, low_memory=False, parse_dates=["datetime"])
    df[["house_Eng", "Ebonics"]] = df[["house_Eng", "Ebonics"]].astype("Int64")
    education_order = ["Less than HS", "High school", "Some college",
                       "Bachelor's", "Some grad school", "Graduate degree"]
    df["education"] = pd.Categorical(df["education"], categories=education_order, ordered=True)
    return df


# ---------------------------------------------------------------------------
# Prepare for model: fill "not asked" immersion blanks with 0 on a copy.
# Models only; never save this to a CSV or use it for charts.
# ---------------------------------------------------------------------------
def prepare_for_model(df):
    model_df = df.copy()
    immersion_cols = ["Eng_country_yrs", "Lived_Eng_per", "house_Eng"]
    model_df[immersion_cols] = model_df[immersion_cols].fillna(0)
    return model_df
