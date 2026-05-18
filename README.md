# Brewers Analytics Assessment

This repository contains a Python-based analytics assessment focused on baseball decision modeling, simulation, and expected-value analysis. The work demonstrates structured problem solving, statistical reasoning, reproducible Python code, and clear documentation of assumptions.

## Project Overview

The assessment includes three analytical problems:

1. **Run Expectancy / Game State Modeling**  
   Builds a baseball inning state space using batter order, outs, base configuration, and runs scored. The model represents non-terminal game states and provides a framework for transition-based run expectancy analysis.

2. **Postseason Standings Simulation**  
   Models remaining head-to-head games between selected MLB teams and simulates possible win-total outcomes using tiebreaker rules and division-winner assumptions.

3. **Player Contract Expected Value Analysis**  
   Compares year-to-year and guaranteed contract structures using WAR projections, injury probability, salary assumptions, and expected value logic.

## Why This Work Matters

This project shows how analytical programming can be used to support decision-making under uncertainty. It combines probability, simulation logic, state-space modeling, and expected-value analysis—skills relevant to sports analytics, business analytics, and applied research roles.

## Repository Structure

```text
brewers-analytics-assessment/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── brewers_assessment.ipynb
├── src/
│   └── brewers_assessment.py
├── reports/
│   ├── brewers_assessment_report.pages
│   └── report_preview.jpg
├── docs/
│   ├── methodology.md
│   └── assumptions.md
└── outputs/
```

## Tools Used

- Python
- NumPy
- Jupyter Notebook

## Key Skills Demonstrated

- Python-based analytical modeling
- State-space design
- Simulation and scenario analysis
- Expected value modeling
- Probability-based decision analysis
- Reproducible coding workflow
- Documentation of assumptions and methodology

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/brewers-analytics-assessment.git
cd brewers-analytics-assessment
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the notebook:

```bash
jupyter notebook notebooks/brewers_assessment.ipynb
```

Or run the Python script:

```bash
python src/brewers_assessment.py
```

## Notes

- The project is self-contained and does not require external datasets.
- All assumptions are documented in the notebook and supporting documentation files.
- The original report is included in Apple Pages format, with a preview image provided in the `reports/` folder.
