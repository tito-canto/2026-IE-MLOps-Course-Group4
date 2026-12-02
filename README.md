# Insurance Cost Prediction

## Setup

You need [Git](https://git-scm.com/) and [Miniconda or Anaconda](https://docs.conda.io/en/latest/miniconda.html).
Run every command from the repository root.

1. **Clone the repository**

   ```bash
   git clone https://github.com/tito-canto/2026-IE-MLOps-Course-Group4.git
   cd 2026-IE-MLOps-Course-Group4
   ```

2. **Create and activate the environment** (Python 3.10.6, pinned packages, test and style tools)

   ```bash
   conda env create -f environment.yml
   conda activate insurance-mlops
   ```

   To update an existing environment after the requirements change, run
   `conda env update -f environment.yml --prune`.

   Without conda: use Python 3.10.6 (the version in `.python-version`), then
   `python -m venv .venv`, activate it, and run `pip install -r requirements-dev.txt`.

   Package versions are set in one place: `requirements.txt` lists what the pipeline needs
   to run, and `requirements-dev.txt` adds notebooks, tests and flake8. `environment.yml`
   only provides Python and pip, then installs `requirements-dev.txt`.
   `tests/test_dependencies.py` fails if an import is missing from these files or a
   version is not pinned with `==`.

3. **Turn on commit attribution** (once per clone). Every commit then ends with an
   `Implemented-by: <name> <email>` line taken from your git config. Use the email on your
   GitHub account, so GitHub also links the commit to your profile.

   ```bash
   git config core.hooksPath .githooks
   git config user.name "Your Name"
   git config user.email "the-email-on-your-github-account"
   ```

4. **Add the data.** Download `insurance.csv` from
   [Kaggle](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset)
   and save it as `data/raw/insurance.csv`. The `data/` folders are git-ignored, so the file
   is never committed. You can also keep it elsewhere and pass `--data` (see below).

5. **Secrets.** None are needed yet. `.env.example` lists the names that later stages will
   need; copy it to `.env` and fill in values only when a stage asks for them. Never commit `.env`.

6. **Check the setup.** Both commands should finish without errors:

   ```bash
   python -m pytest --cov=src --cov-branch
   python -m flake8 src tests          # settings in .flake8: 120-character lines, nothing ignored
   ```

## Running the pipeline

```bash
python -m src.main                                     # uses data/raw/insurance.csv
python -m src.main --data "C:\path\to\insurance.csv"   # or any local copy
```

The command cleans and validates the data, trains a linear model that minimises absolute error
(median regression, `model.objective` in `config.yaml`), and scores the
final model in memory on the reserved sample (10% of rows, never used for fitting). It writes
the cleaned CSV and the reserved-sample predictions, then applies the **quality gate**
(`quality_gate` in `config.yaml`). **The model bundle is saved only if the gate passes:** if the
reserved-sample MAE is above the threshold, it logs `Quality gate failed`, exits with code 1 and
writes no model, so `paths.model` keeps the last approved model (if any). With the current
threshold (0.90 × the measured baseline MAE, see [Goal and success metrics](#goal-and-success-metrics))
the current model **passes the gate** (MAE 1,501.5 against 2,181.2).

Predictions from this command are held-out evaluation predictions. For new records use
`python -m src.infer --data <new-records.csv>`. Each step can also run on its own:
`python -m src.load_data`, `src.clean_data`, `src.validate`, `src.train`, `src.baseline` and
`python -m src.evaluate --data <held-out.csv>`. Raw data and generated outputs remain untracked.
Every command logs to the console and appends to `logs/pipeline.log` (never overwrites it).
Logging is set up once by `src/logging.py`, called from `main.py` (and from each stage's own
command), with the level, file and format from the `logging` section of `config.yaml`; every
module gets its logger with `logging.getLogger(__name__)`, so its messages share those settings
and are tagged with the module name. The log file is git-ignored.

`src/features.py` defines the shared feature recipe. Training selects the categorical
reference levels on the training split, fits median imputation on the appropriate fit
data, and saves the fitted recipe with the model, so inference repeats exactly
what training did.

> The insurance company should invest in an MLOps cost-prediction solution to reduce operational costs and improve accuracy over manual historical comparisons.

## 1. Business case

### Context

- **Client:** Sad Insurers Associated, health insurance industry, analytics department
- **Maturity:**
  - Data: LOW, because the dataset contains approximately 1,300 rows only
  - Tools: LOW, because the client does not provide stronger hardware, so we are limited to personal devices
  - Processes: LOW, because we are currently building the workflow structure for delivery and responsibility assignment
  - People: MEDIUM, because the analytics department consists of a limited number of employees with experience in the area
- **Owner after delivery:** internal analytics team (us)

### Problem and baseline

The sales team wants to predict how much it will cost the company to provide coverage to a prospective client based on their personal context.

Today they determine this based on previous costs for customers with similar contexts.

**Baseline (similar-customers method), measured:** each customer's cost is estimated as the
mean `charges` of past customers with the same smoker status, age band (under 30, 30–39,
40–49, 50+) and BMI band (WHO: under 18.5, 18.5–25, 25–30, 30+). Past customers are the
development rows; the estimate is scored on the reserved sample (134 customers, seed 47),
the same rows the model's quality gate uses. The method is implemented in `src/baseline.py`
(settings in the `baseline` section of `config.yaml`): `python -m src.baseline` reproduces the
numbers below, and every `python -m src.main` run logs it next to the model.

| Measure (reserved sample, n = 134) | Similar-customers baseline | Current model (median, with interactions) | Median without interactions | Previous model (OLS) |
| --- | --- | --- | --- | --- |
| `mae` (in `charges` units per customer per year) | 2,423.5 | **1,501.5** | 2,806.4 | 4,035.4 |
| Cost-underestimation rate (`underestimation_rate`) | **26.1%** | 53.0% | 57.5% | 41.0% |
| Average amount underestimated per customer per year | **1,098** | 1,263 | 1,628 | 2,275 |
| For reference: `mae` of predicting the overall mean | 9,932.0 | n/a | n/a | n/a |

The current model beats the baseline on MAE (38% lower) but **not** on the business KPI: it
underestimates twice as many customers, and by more on average. Every group in the baseline had matching past customers, so
no fallback was needed. These values come from the historical dataset; the live rate must be
re-measured on real sales quotes.

### Goal and success metrics

| Type | Metric (exact name) | Baseline | Target or threshold |
| --- | --- | --- | --- |
| Business KPI | Customer cost-underestimation rate (percentage of customers whose actual medical charges exceed the estimated coverage cost) | 26.1% (historical data) | At least 20% below the baseline rate, i.e. 20.9% or lower, within 6 months of deployment (proposed target). Computed on every run as `underestimation_rate` |
| ML metric (quality gate) | `mae` on the reserved sample | 2,423.5 (similar-customers method) | `model_mae <= 0.90 * baseline_mae` = **2,181.2**, enforced as `quality_gate` in `config.yaml` |
| Limit | Response time | 7.4 ms median per prediction (measured on a laptop) | Under 1 second, enforced by `tests/test_infer.py` |
| Limit | Cost per prediction | Not measured yet | Under $0.01 |

- Both `mae` values are calculated on the same reserved sample, so the comparison is fair
- Every `python -m src.main` run checks the gate and stops with `Quality gate failed` when the
  model misses it, so a run always says whether the model meets the MAE target
- The 10% and 20% improvements are proposed targets, not measured company results

#### Training loss = evaluation metric

The case is judged on **MAE**, the average absolute error in `charges` units per customer,
because that is the money the sales team gets wrong on a typical quote. So the model is trained
to minimise **absolute** error: median (least absolute deviation) regression, set as
`model.objective: "absolute_error"` in `config.yaml`. Training, the quality gate and this README
now use the same metric (`mae`), threshold (2,181.2) and direction (lower is better).
`python -m src.main` logs a warning if the objective and the gate metric ever disagree, and
`tests/test_train.py` fails if the project config does.

The notebook's ordinary least squares (OLS) minimised **squared** error instead, so a few very
expensive customers (mostly smokers with high BMI) pulled the fit. Switching the objective cut
the reserved-sample MAE from 4,035.4 to 2,806.4 (−30%), with the same features. Adding a BMI ≥ 30
flag and smoker interactions with age, BMI and that flag (`features` in `config.yaml`) cut it to
1,501.5. They were chosen on the train/test split (test MAE 3,484 to 1,978), not on the reserved sample.

**Trade-off the team must weigh:** a median model is too low for about half of all customers
by design, so the business KPI got worse than OLS (53.0% underestimated, from 41.0%). MAE and the
underestimation rate pull in opposite directions. If the KPI matters more than MAE, the gate
should judge `underestimation_rate` (supported) and the model should predict a higher quantile;
that is a business decision, not a technical one. Any
replacement must pass the same gate.

### Solution

The sales team receives an estimate of what will be billed yearly for the person, to determine available insurance plans for the customer (in the future it could also be used to classify whether to provide coverage or not).

The model predicts the amount billed from `age`, `bmi`, `children`, `smoker` and `region`, on request. `sex` is not used (see Personal data).

If the model is unavailable or unsure: fall back to generic plan options.

### Data

- **Source:** open-source dataset obtained from Kaggle ([link](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset)), 1,338 rows, 7 columns. One row represents one person who bought insurance
- **Target:** `charges`, the medical insurance cost billed to the individual, yearly
- **Availability:** input data will be captured on demand during meetings with the client
- **Refresh:** data will be refreshed using new historical data captured throughout the year
- **Data safety:** everything is encrypted, and devices format themselves after more than 10 wrong password attempts in a row

#### Personal data

**Yes, this is personal data, and part of it is health data.** In production every input row
describes a real, identifiable prospect captured during a sales meeting. `bmi` and `smoker`
reveal health information, which the GDPR treats as a special category (Art. 9): it needs an
explicit legal basis (for example explicit consent), a data protection impact assessment
before go-live, and only the fields the model really needs. The Kaggle training data has no
names or IDs, but it holds the same health fields.

Which fields we really need, based on the median-regression fit on all development rows
(effects on the median cost; smoking, BMI and age act together, so read them as a group):

| Field | Sensitivity | Effect on `charges` (coefficient, p-value) | Decision |
| --- | --- | --- | --- |
| `smoker` | Health data | About +33,500 for a smoker aged 40 with BMI 35, +13,600 with BMI 25 (largest effect) | Needed |
| `age` | Personal | +264 per year, p < 0.001 | Needed |
| `bmi` | Health data | For smokers: +490 per BMI point and +14,923 from BMI 30, both p < 0.001; none for non-smokers (p = 0.95) | Needed |
| `children` | Personal | +416 per child, p < 0.001 | Needed (small effect, low sensitivity) |
| `region` | Personal | −153 to −615 versus northeast (northwest p = 0.052, others p < 0.001) | Under review; drop if a model without it passes the gate |
| `sex` | Personal, protected characteristic | Measured before the interactions: −405 for men, p < 0.001; removing it raised MAE by only 30 (about 1%) | **Not used.** Removed from `config.yaml`: protected characteristic, tiny accuracy gain |

What we do **not** collect or keep: names, contact details, ID or policy numbers, and any
other health data. The model needs none of them. Inputs are used to produce a quote and are
not stored next to an identifier. The saved model drops its training rows (`remove_data()` in
`src/train.py`), and raw data and outputs stay out of Git (`.gitignore`). Device encryption
protects the data at rest, but minimisation is the main safeguard: the less we collect, the
less can leak.

### Value, cost and risks

- **Target benefit over a non-AI approach (not achieved yet, see the evidence below):** more accurate cost estimates than manually selecting customers with similar characteristics, reducing financial losses from underestimating coverage costs. Measured by a 20% reduction in the customer cost-underestimation rate
- **Rough cost:** 1 data scientist or ML engineer, 1 data engineer and 1 sales stakeholder; Python, scikit-learn and existing company infrastructure; approximately 6 to 8 weeks
- **Scales to:** other insurance products, geographical regions, customer segments and claims-cost forecasting

#### Is the MLOps investment worth it? Evidence so far

All figures are measured on the same reserved sample (134 customers) and reproduced by
`python -m src.baseline` and `python -m src.main`.

| Question | Evidence |
| --- | --- |
| Does the model beat the current method? | **On MAE, yes; on the KPI, no.** MAE 1,501.5 vs. 2,423.5, but 53.0% vs. 26.1% of customers underestimated |
| What is at stake per customer? | The current method underestimates by 1,098 per customer per year on average; the current model by 1,263 (OLS: 2,275) |
| What does it cost to run? | A full training run takes about 3 seconds and one prediction about 7 ms on a laptop; no paid infrastructure is used yet |
| How much complexity does it add? | 11 Python modules, about 350 automated tests and one config file, maintained by the team |
| What does the pipeline give even before the model wins? | A reproducible baseline, data validation, and a quality gate that stops any model that does not beat the current method by 10% |

**What this means:** the model is now clearly more accurate on a typical quote and passes the
quality gate, but it underestimates twice as many customers as the current method. Since the case's
business KPI is that underestimation rate (target 20.9% or lower), passing the gate alone is not
enough to replace the current method. **Decision needed (team):** whether to judge the model on
`underestimation_rate` as well, and predict a higher quantile than the median.

| Risk | Mitigation |
| --- | --- |
| Biased predictions | Evaluate errors across customer segments |
| Inaccurate predictions | Monitor `mae` and flag high-risk estimates for human review |
| Poor generalisation | Validate on unseen data and monitor model performance |

### Open gaps

- **Context:** realistic target level (manual, pipeline or automated delivery) not chosen
- **Problem:** pain point (what goes wrong with the current method) not stated; the baseline is measured on historical data only
- **Model:** it passes the MAE quality gate (1,501.5 vs. 2,181.2 required) but misses the business KPI (53.0% underestimated vs. a 20.9% target); `sex` and `region` have not been re-tested with the interactions
- **Metrics:** `mae` does not measure the direction of errors; training on it makes the model underestimate 53.0% of customers. Whether the gate should judge `mae` or `underestimation_rate` is not decided
- **Solution:** legal or policy basis for using `bmi` not documented; future coverage decisions in or out of scope not decided; person responsible for the final decision not named; no rule for what triggers the fallback; GitHub Pages cannot serve real-time predictions, so hosting must be revisited
- **Data:** owner, licence and whether the data is simulated To be confirmed; label source not stated; retraining frequency not set, and labels only arrive after a full year of coverage; self-reported `smoker` and `bmi` not addressed; legal basis for processing health data and the impact assessment not yet done; the raw and processed CSVs still contain `sex` (the model ignores it), so ingestion should drop unused fields
- **Risks:** no data quality or operational risk listed; `mae` monitoring is delayed by about a year with no early-warning monitor; infrastructure cost conflicts with tools rated LOW and is not labelled as an estimate
- **Key takeaway:** no reproducibility, testing or monitoring benefit named; mentions operating costs, which the KPI does not measure
- **Limits and operations:** cost per prediction not measured; `mae` and KPI monitoring, the fallback rule and the prediction API are not implemented yet (next deliverable: automation)
