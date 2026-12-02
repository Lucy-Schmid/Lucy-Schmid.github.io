# Lucy Schmid — Data Science Project
Chemical Engineering, University of Florida
---
## Term Project: Predicting Lithium Carbonate Prices Using Machine Learning: A Comparison of Regression Algorithms and Predictive Uncertainty
**The question.** How accurately can machine learning algorithms forecast lithium carbonate prices using historical commodity prices and macroeconomic indicators, and how does predictive uncertainty vary across market conditions?

## Motivation

Lithium prices historically have gone through periods of ups and downs. The main drivers behind this volatility include global economic conditions, commoditiy prices, GDP, currency exchange rates, EV demand, mine supply, and unpredictable phenomena such as pandemics and wars. This market dynamic poses serious challenges for battery manufacturers and smaller miners as lower prices make it harder to survive due to lower profit margins. Accurate price forecasting can aid in hedging, pricing decisions, and production planning.

This project compares various machine learning methods to determine the optimal approach for lithium carbonate price prediction. It investigates whether external market and macroeconomic fundamentals can be used to classify future lithium carbonate prices into low, medium, and high price regimes. It also examines whether using monthly or weekly observations produces better classification performance.

## Project Overview

This project investigates whether monthly market indicators can be used to forecast the next month's lithium carbonate price in China. The target variable is **Selected lithium carbonate price (CNY/metric tonne)**.

The analysis combines historical lithium carbonate prices with selectedmarket and macroeconomic indicators. The primary objective is to compare regression models for one-month-ahead price forecasting and evaluate the uncertainty associated with those forecasts.

The primary objective of this project is to compare monthly and weekly machine learning models for predicting lithium carbonate price regimes in China.

Rather than forecasting an exact future price, the project treats price prediction as a classification problem. Future lithium carbonate prices are categorized into three regimes:

Low: Prices below the lower training-period threshold.

Medium: Prices between the lower and upper thresholds.

High: Prices above the upper training-period threshold.

The thresholds are determined using the 33rd and 67th percentiles of the training-period price distribution. This ensures that future test observations are not used to establish the classification boundaries.

Two modeling approaches are developed:

Monthly fundamentals model: Uses monthly market and macroeconomic indicators to predict the following month's lithium carbonate price regime.

Weekly fundamentals model: Uses weekly lithium carbonate price observations and monthly market fundamentals to predict the following week's price regime.

The central research question is whether increasing the observation frequency from monthly to weekly improves the ability of machine learning models to identify changes in lithium carbonate price regimes.

## Research Questions

Can external market and macroeconomic indicators predict future lithium carbonate price regimes?

How does the classification performance of monthly and weekly models compare?

Which machine learning algorithms perform best when predicting low, medium, and high lithium price regimes?

Which market and economic indicators contribute most to model predictions?

What are the limitations of using monthly and weekly fundamentals to predict a volatile commodity market?



## Data and Features

The project uses a consolidated dataset containing lithium carbonate prices and external market, commodity, financial, battery-market, and macroeconomic indicators.

The target variable is lithium carbonate price, expressed in Chinese yuan per metric tonne (CNY/t).

# Predictor Variables

The models use external market and economic indicators, including:

Lithium hydroxide prices

LME copper prices

LME cobalt prices

LME nickel prices

Tesla, Albemarle, and SQM share prices

CNY/USD exchange rate

Chinese and U.S. macroeconomic indicators

Electric vehicle and battery-market indicators

Japanese battery production, shipments, and inventory indicators

Other available commodity and lithium-market indicators

The project focuses on external fundamentals rather than using historical lithium carbonate prices as predictive features.

# Monthly Dataset

The monthly dataset contains monthly observations of lithium carbonate prices and selected external market indicators.

Monthly predictors are used to classify the following month's lithium carbonate price regime.

# Weekly Dataset

The weekly dataset combines weekly lithium carbonate price observations with monthly external market indicators.

The monthly fundamentals are aligned with weekly observations and used to predict the following week's lithium carbonate price regime.

Because the underlying market fundamentals are primarily monthly, some predictor values are repeated across multiple weekly observations.

## Methods

# 1. Data Cleaning and Processing

The first notebook consolidates and prepares the original datasets for modeling.

The processing workflow includes:

Cleaning and standardizing date columns.

Identifying and removing duplicate or unsuitable variables.

Selecting relevant numeric market and macroeconomic predictors.

Aligning predictor observations with future lithium carbonate prices.

Creating separate monthly and weekly model-ready datasets.

Removing observations with missing target values.

The resulting datasets are structured for chronological machine learning analysis.

# 2. Price Regime Classification

Continuous lithium carbonate prices are converted into three categorical regimes: Low, Medium, and High.

The 33rd and 67th percentile thresholds are calculated using training-period prices only. The same thresholds are then applied to the test period.

This approach prevents information from future observations from influencing the definition of the price regimes.

# 3. Model Selection

The monthly and weekly datasets are evaluated using supervised classification algorithms.

The modeling workflow includes algorithms such as:

Logistic Regression

Random Forest

Gradient Boosting

XGBoost

The models are trained to predict the next observation's lithium carbonate price regime using the available external fundamentals.

# 4. Model Tuning and Validation

The data is divided chronologically into training and testing periods, preserving the time order of observations.

Hyperparameters are evaluated using time-series cross-validation within the training data. This allows models to be compared while respecting the sequential nature of the dataset.

The final test period is reserved for evaluating model performance on unseen observations.

# 5. Model Evaluation

Model performance is evaluated using several classification metrics:

Accuracy: Percentage of observations assigned to the correct price regime.

Balanced Accuracy: Average recall across the Low, Medium, and High classes.

Precision: How often predictions for a particular regime are correct.

Recall: How effectively the model identifies observations belonging to each regime.

Macro F1-score: Combines precision and recall while giving equal weight to each class.

ROC-AUC: Measures the model's ability to distinguish between price regimes across classification thresholds.

Confusion matrices and ROC curves are also used to examine classification performance.

# 6. Monthly and Weekly Comparison

The final notebook compares the results of the monthly and weekly models.

The comparison examines:

Classification performance across evaluation metrics.

Differences in model performance between observation frequencies.

ROC curves and AUC values.

The relative performance of individual algorithms.

The goal is to determine whether weekly market information provides a meaningful improvement over monthly fundamentals when classifying future lithium carbonate price regimes.

## Repository Contents

Repository structure:

Lucy-Schmid.github.io/
│
├── Data/
│   └── lithium_consolidated_monthly.csv
│
├── Results/
│   ├── figures/
│   └── tables/
│
├── notebooks/
│   ├── Cleaning and Prep/
│   │   ├── 01_Data_Cleaning_and_Exploration.ipynb
│   │   └── 02_Correlation_and_Feature_Selection.ipynb
│   │
│   └── Modelling and Comparison/
│       ├── 03_Univariate_Forecasting.ipynb
│       ├── 04_Multivariate_Forecasting.ipynb
│       └── 05_Model_Comparison_and_Uncertainty.ipynb
│
├── src/
│   ├── features.py
│   └── utils/
│       └── logger.py
│
├── README.md
└── requirements.txt


## How to Run

1.  Clone or download this repository.

2.  Install Python and Jupyter Notebook or JupyterLab.

3.  Install the required packages:

    ``` bash
    pip install numpy pandas matplotlib scikit-learn jupyter
    ```

4.  Place the CSV dataset in the location expected by the notebook.

5.  Open
    `Lithium_Carbonate_Forecasting.ipynb`.

6.  Run the notebook from top to bottom.

## Evaluation

Regression models are evaluated on the held-out test period using:

-   Root Mean Squared Error (RMSE)
-   Mean Absolute Error (MAE)
-   Coefficient of determination (R²)

Classification is evaluated using accuracy, precision, recall, F1-score, and a confusion matrix. Model performance should be compared using held-out chronological observations rather than training performance alone.

## Limitations

-   The complete-case modeling dataset is relatively small, which can make model rankings and uncertainty estimates unstable.
-   The lithium carbonate price series combines source segments; changes in data source may introduce differences in price levels.
-   Some market indicators may not have been publicly available at the exact forecast date because of reporting or publication delays.
-   Monthly market observations can be serially dependent, so random train/test splitting would risk information leakage.
-   Low, medium, and high categories are relative to the training-period price distribution, not fixed industry price thresholds.
-   Gaussian Process intervals depend on the selected kernel and modeling assumptions. Historical error bands assume past forecast errors are informative about future errors.

Results should be interpreted as model-based estimates rather than definitive predictions of lithium market prices.

## Acknowledgments

This project was completed as part of **ECH 6845: Chemical Process Data
Science** at the University of Florida. Special thank you to Dr. Sumant Patankar!

------------------------------------------------------------------------

*Project status: analysis and model comparison in progress. Numerical results will be added after the notebook is run and final model

---
## About me
Master's Student in Chemical Engineering interested in metals & mining. Contact: schmidlucy@ufl.edu