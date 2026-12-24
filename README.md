# Global Life Expectancy: A Statistical Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

How do schooling, adult mortality, income, and development status relate to life expectancy? This project answers that with a reproducible Python analysis of WHO data covering **133 countries** from **2000 to 2015** (1,649 complete country-year records, 22 variables).

It was built for the Statistical Analysis course at the Faculty of Computer and Information Sciences, Ain Shams University.

## Key findings

| Question | Result |
|---|---|
| How big is the gap between developed and developing countries? | **11.0 years** (78.7 vs 67.7), Welch's t-test, p < 0.001 |
| Which single variable tracks life expectancy best? | **Schooling**, r = 0.73, explaining 52.9% of the variance |
| What about adult mortality? | r = -0.70, explaining 49.4% of the variance |
| Is GDP a good predictor alone? | Weaker: r = 0.44, rising to 0.53 on a log scale |
| How well does a five-variable model do? | **Test R² = 0.747**, with an average error of about 3 years |

These are statistical associations in observational data, not proof of cause and effect.

![Regression plots](charts/05_regression_plots.png)

<table>
  <tr>
    <td><img src="charts/04_correlation_heatmap.png" alt="Correlation heatmap of the key variables" /></td>
    <td><img src="charts/08_ml_actual_vs_predicted.png" alt="Actual versus predicted life expectancy" /></td>
  </tr>
  <tr>
    <td align="center">Correlation between key variables</td>
    <td align="center">Model predictions on unseen data</td>
  </tr>
</table>

## What the analysis covers

1. **Data preparation:** column clean-up, missing values, duplicates, and data-quality checks
2. **Descriptive statistics:** centre, spread, skewness, kurtosis, and IQR outliers for six variables
3. **Visual exploration:** bar and pie charts, histograms, and boxplots
4. **Correlation and simple regression:** Pearson matrix and three single-predictor models
5. **Sampling distribution:** a 1,000-sample simulation of the Central Limit Theorem (n = 30 and n = 50)
6. **Estimation:** a 95% confidence interval for the mean, checked against the full dataset
7. **Hypothesis testing:** Welch's two-sample t-test and a correlation significance test
8. **Machine learning:** multiple linear regression with an 80/20 train-test split

## Run it

```bash
git clone https://github.com/CybrAdm/Life-Expectancy-Analysis.git
cd Life-Expectancy-Analysis
pip install -r requirements.txt
python statistical_analysis.py
```

The script prints every statistic to the console and regenerates all eight figures in `charts/`. Random seeds are fixed, so the numbers match the report.

## Project structure

```
Life-Expectancy-Analysis/
├── statistical_analysis.py      # the full analysis, in eight sections
├── Life_Expectancy_Data.csv     # cleaned dataset
├── requirements.txt
├── charts/                      # generated figures
└── docs/
    ├── Statistical_Analysis_Project_Report.docx
    ├── Project_Proposal.pdf
    ├── Discussion_Guide_AR.pdf  # Arabic
    ├── Team_Coding_Guide.pdf    # Arabic
    └── Team_Work_Division.pdf   # Arabic
```

## Data quality notes

The public dataset has known problems, which the script reports instead of hiding:

- 874 rows have an average BMI above 40 and 218 fall below 15, which is not realistic for a whole country. BMI results should be read with caution.
- 48 rows list an income composition of 0, and 58 rows list GDP per capita under 50 USD.

## Team

| Member | Contribution |
|---|---|
| Adam Ahmed Abdelbaset | Sampling distribution and confidence interval |
| Salah El-Din Ibrahim | Data preparation and descriptive statistics |
| Youssef Ehab Makram | Visualisation, correlation, and simple regression |
| Youssef Allam Abdallah | Hypothesis testing and the regression model |

## Data source

[Life Expectancy (WHO)](https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who) on Kaggle, compiled from the WHO Global Health Observatory and United Nations data.
