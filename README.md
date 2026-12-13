# The Rich Get Richer? Option Trading and Wealth Inequality in an Agent-Based Market

Financial Mathematics, HSE FCS DSBA, 2026  
Arina Miroshnichenko, Egor Ivanov, Maria Stolbova

## Market and experiment

We simulate 120 agents trading one stock. Dealers sell European bull call spreads,
quote them with Black–Scholes and an EWMA volatility estimate, and partially
delta-hedge their positions. We measure the change in wealth Gini from step 300
to step 1,500.

Each scenario has 40 independent runs. The first 300 steps serve as burn-in.
The hypotheses, test directions and analysis rules are in analysis_plan.json.


The tests support H1. The H2 and H3 effect estimates point in the opposite
direction to their hypotheses. The estimated difference is positive at all five
premium budgets (1%, 2.5%, 5%, 7.5% and 10% of buyer wealth). All five Holm-adjusted
p-values are below 0.001.
See tests.csv and analysis.json.

We fit price impact to the annualised volatility of daily S&P 500 closes from
FRED in 2020–2023. The 2024–2025 closes provide the comparison for validation.
With universal access, the simulation generates positive excess kurtosis, below
the level in the index. It misses the observed volatility clustering and leverage effect.

## Run the project

Use Python 3.12:


python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s src -p 'test_*.py'


On Windows activate with `.\.venv\Scripts\Activate.ps1`.
To recreate the analysis from the archived CSV files:

python src/analyze.py

The analysis recreates the three example logs if they are missing. To run
calibration and all 280 simulations again in a separate directory:

python src/download_data.py
python src/experiment.py --results-dir results_recomputed
python src/analyze.py --results-dir results_recomputed