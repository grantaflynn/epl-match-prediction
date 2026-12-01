# Premier League Match Outcome Prediction

Predicting whether an English Premier League match ends in a **home win, draw, or away win**, using 26 seasons of match data (2000-01 to 2025-26) and three tree-based models in scikit-learn: a decision tree, a random forest, and gradient-boosted trees.

**Main notebook:** [`epl_match_prediction.ipynb`](epl_match_prediction.ipynb)

## Results

All models were tuned on 2001-02 to 2023-24 and then evaluated **once** on two held-out seasons, 2024-25 and 2025-26 (760 matches).

| Model | Accuracy | Log loss ↓ | RPS ↓ |
|---|---|---|---|
| Bookmakers' odds (benchmark) | 51.6% | 0.993 | 0.201 |
| Elo only (logistic regression baseline) | 50.4% | 1.011 | 0.207 |
| **Random forest** | 50.5% | 1.014 | 0.207 |
| Gradient-boosted trees | 50.8% | 1.022 | 0.208 |
| Decision tree | 51.2% | 1.026 | 0.210 |
| Always predict a home win | 41.7% | 1.084 | 0.232 |

*Log loss and RPS (ranked probability score) measure the quality of the predicted probabilities; lower is better. The models were tuned on log loss.*

**Key findings**

- **All three tree models beat the naive baseline by a wide margin**: about 9 points more accuracy, and log loss falls from 1.084 to 1.014 for the random forest.
- **The tree models perform about the same as a one-feature Elo model.** A paired bootstrap on the test set puts the random forest's gap to Elo at +0.003 log loss (95% interval −0.007 to +0.012), which is indistinguishable from zero. The boosted trees and the decision tree are measurably worse than Elo. Most of the predictable signal comes down to how strong each team is, which a well-built Elo rating captures in a single number. Shot dominance (share of shots on target over the last 10 matches) is the next most useful feature.
- **No model beats the bookmakers.** Their odds include injuries, line-ups and news that this dataset doesn't have. Even giving the random forest the market's probabilities as extra features doesn't catch the market on its own.
- **Draws are never predicted**, by any model or by the bookmakers. Even in evenly matched games a draw happens only about 30% of the time, so it is almost never the single most likely outcome.
- **Confidence is meaningful.** When the random forest gives an outcome more than a 65% chance, it is right 66% of the time. Below 45%, it is right 41% of the time.
- **Home advantage has shrunk.** Home teams won 41.7% of test-season matches compared with 45.7% across all 26 seasons, and every model slightly overestimates the strongest home favorites.

## How it works

1. **Load and validate.** One CSV per season is loaded, a few file-format quirks are handled, and data checks verify that every season has 380 matches, every team plays 38, and every result matches its score.
2. **Market probabilities.** Bookmakers' odds are converted to probabilities, each bookmaker's margin is removed, and the results are averaged across bookmakers. These serve as a benchmark.
3. **Reshape.** Each match becomes two rows, one per team, so each club's full home-and-away history can be tracked.
4. **Feature engineering.** 148 pre-match features. Each team-level feature appears for the home team, the away team, and as the difference between them:

   | Group | Examples |
   |---|---|
   | Recent form | points, goals, shots, shots on target and corners over the last 5 and 10 matches |
   | Rates | win, draw, clean-sheet and failed-to-score rates, cards and fouls over the last 10 |
   | Shot ratios | share of shots and shots on target, shot accuracy, finishing and goalkeeping rates |
   | Venue form | home team's last 5 home games and away team's last 5 away games |
   | Season to date | points and goal difference per game, and league position rebuilt before every matchday |
   | Elo rating | custom Elo with home advantage, margin of victory, between-season regression, and ratings for promoted teams |
   | Context | rest days, win/unbeaten/winless streaks, previous-season record, promoted flag |
   | Head-to-head | points and goal difference in the last 6 meetings between the two teams |

   Every feature uses only matches played **before** kickoff (`shift(1)` within each team's history), and the notebook includes explicit leakage checks.
5. **Validation.** Expanding-window time-series cross-validation: each fold trains on all seasons before a validation season, for each of 2019-20 to 2023-24. A random split would let the model learn from the future.
6. **Models.** `DecisionTreeClassifier` (grid search), `RandomForestClassifier` and `HistGradientBoostingClassifier` (randomized search), all tuned on log loss. Evaluation uses accuracy, log loss, Brier score, RPS, calibration curves, a paired bootstrap against the Elo baseline, and permutation feature importance.

## Run it yourself

Requires Python 3.11+.

```bash
git clone https://github.com/grantaflynn/epl-match-prediction.git
cd epl-match-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `epl_match_prediction.ipynb` and run all cells. A full run takes about 4-5 minutes on a laptop, mostly for the random forest's hyperparameter search.

## Project structure

```
├── data/                        # one CSV per season: E0 2000-2001.csv ... E0 2025-2026.csv
├── epl_match_prediction.ipynb   # full analysis: data, features, models, evaluation
├── requirements.txt
└── README.md
```

## Limitations and next steps

- **No expected goals (xG).** xG is one of the strongest public predictors of future results. Adding it would need a second data source, such as FBref or Understat.
- **No squad information.** Injuries, suspensions and line-ups are much of what the bookmakers know that this model doesn't.
- **League matches only.** Rest days don't count cup or European fixtures.
- **Draws.** A goals-based model (Poisson or Dixon-Coles) would model draws directly instead of leaving them as the leftover outcome.

## Data

Match results, statistics and betting odds come from [football-data.co.uk](https://www.football-data.co.uk/englandm.php), which provides them free of charge.
