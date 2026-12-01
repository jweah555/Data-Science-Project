# Which Attributes Shape Language Comprehension the Most?

An AI-assisted data science report on how a person's attributes, such as the age they started learning English, immersion, native language, speaker group and education, relate to their English grammar score. Built with Streamlit, scikit-learn and Claude through LangChain.

CSC 405 Final Project, Fall 2026 · James Weah

## Dataset

**OSF Language Comprehension Data Set**: the data from Hartshorne, Tenenbaum & Pinker (2018), *A Critical Period for Second Language Acquisition: Evidence from 2/3 Million English Speakers*.

- **Source:** https://osf.io/pyb8s/files/osfstorage
- **What it is:** answers to an online English grammar quiz, plus a questionnaire about each participant: age, the age they started learning English, native languages, countries lived in, education and more.
- **Size:** `data.csv` has about 669,000 rows. This project uses a random sample of **50,000 unique participants**.
- **Score:** `elogit`, the log-odds of the share of quiz questions answered correctly. Higher is better.

## Objective

The main research question: **how much does the age someone starts learning English affect their grammar score, and can that age predict the score?**

The report also looks at:
- whether living in an English-speaking country (immersion) helps
- how native speakers, late learners and foreign speakers compare
- whether native language and education matter

## What the report contains

The Streamlit app (`src/app/report.py`) presents the full workflow on one page:

1. **Data cleaning:** 18 steps, each shown with its code, the reason for it, and before/after results. Examples: removing duplicates, normalizing education levels and country and language names, grouping rare values, and treating "not asked" blanks differently from missing answers.
2. **Data summary and AI overview:** Claude reviews the cleaned data.
3. **Exploratory data analysis:** Claude suggests plots. Six plots are drawn, each with a short summary of its finding written by Claude.
4. **Statistical analysis:** a Welch's t-test (immersion), a one-way ANOVA (speaker groups) and a Pearson correlation (starting age). Each one states its null hypothesis, the test statistic, the p-value and an effect size, with an interpretation by Claude.
5. **Machine learning:** Linear Regression (baseline) and Random Forest (advanced model), both predicting `elogit`, compared on R², MAE and RMSE, with charts and interpretations by Claude.

Every AI call goes through **LangChain** (`ChatAnthropic`) to the Anthropic API.

## Key results

| | Result |
|---|---|
| Starting age | Scores stay about level for early starters (≈ 2.9) and fall to ≈ 2.0 for those who started at 18–25 |
| Speaker groups | Native 3.50, foreign 2.89, late learners 2.54 (ANOVA p < 1e-300, η² = 0.20) |
| Immersion | Learners with immersion 2.92 vs. 2.49 without (t = 35.8, Cohen's d = 0.47) |
| Models (test R²) | Linear Regression 0.297, Random Forest 0.318. Starting age is the Random Forest's most important input |

## Project structure

```
data/                     # dataset (data.csv is downloaded separately, see below)
src/app/report.py         # the Streamlit report
src/app/helpers.py        # load_data() and prepare_for_model()
figures/                  # all 11 report charts as PDFs (6 EDA, 5 model)
report/                   # exported report, extra EDA charts and presentation slides
.streamlit/secrets.toml   # your API key (not committed)
```

## How to run

**Requirements:** Python 3.11 or newer (developed with Python 3.13) and an Anthropic API key.

1. **Clone the repository**
   ```bash
   git clone https://github.com/jweah555/Data-Science-Project.git
   cd Data-Science-Project
   ```

2. **Install the libraries**
   ```bash
   pip install streamlit pandas matplotlib seaborn scipy scikit-learn langchain-anthropic pydantic
   ```

3. **Add the data.** `data.csv` is too large for GitHub. Download it from https://osf.io/pyb8s/files/osfstorage and save it as `data/data.csv`.

4. **Add your API key.** Create `.streamlit/secrets.toml` in the project folder:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   You can get a key at https://console.anthropic.com. This file is listed in `.gitignore`, so it is never committed.

5. **Run the app** from the project folder:
   ```bash
   streamlit run src/app/report.py
   ```
   Then open the link it prints, usually http://localhost:8501.

**Notes:**
- The first page load takes a few minutes. The app cleans the data, trains both models and sends several requests to Claude, which use API credit. Results are cached for the rest of the session.
- If no file is uploaded, the app uses `data/data.csv` and saves the cleaned sample to `data/sample_50k_analysis.csv`. An uploaded CSV must have the same columns as `data.csv`. Its cleaned version is offered as a download instead of being saved.

## Use of AI

Claude was used in two ways:
- **Inside the app, through LangChain:** for the data overview, plot suggestions and plot code, plot summaries, and the interpretation of the statistical tests and both models.
- **During development:** as a coding assistant, for writing pandas cleaning code, finding data problems and building the report.

AI suggestions were checked before they were used. For example, Claude suggested 24 EDA plots. Six were chosen, and the rest were left out because they needed columns the data doesn't have (such as language families or a world map) or repeated other findings.
