# Stock Price Analysis (2017-2022)

A university team project that explores the daily prices of ten large US companies and compares three regression models. It is a learning project, not a forecasting or trading system.

## Data

About 12,580 daily records for Apple, Amazon, Google, JPMorgan, Microsoft, Netflix, NVIDIA, Tesla, Visa and Walmart. Source: [Stock Price History, Top 10 Companies](https://www.kaggle.com/datasets/mdwaquarazam/stock-price-history-top-10-companies) on Kaggle.

## Method

1. Removed duplicates, checked for missing values and converted dates.
2. Explored price trends, pair plots and correlations.
3. Predicted the closing price from the same day's opening price, trading volume and company, with a random 70/30 split.

## Results

| Model | R² |
|---|---|
| Linear regression | 0.998 (test) |
| Fixed effects (panel) | 0.998 (training data) |
| Ridge regression | 0.998 (cross-validation) |

**These scores are high for a simple reason.** A stock usually closes near where it opened, so the opening price explains almost all of the closing price. The models do not predict future prices.

The project report also covers an LSTM tried on Tesla data, which overfitted. Its code is not in this notebook.

## What I would change

- Predict the next day's return instead of the same day's closing price
- Split the data by date, so the model is tested only on later days
- Compare every model with a simple baseline, such as "no change from today"

## Files

- `Final Project code .ipynb`: cleaning, analysis and models
- `ZAll_Combine_Stock_Histry.csv`: price data
- `predicted_data.csv`: predictions from the fixed effects model
- `*.png`: result charts

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels linearmodels jupyter
jupyter notebook "Final Project code .ipynb"
```

## Author

Manoj Mareedu, with three classmates at The University of Texas at Dallas.
[GitHub](https://github.com/ManojMareedu) · [LinkedIn](https://www.linkedin.com/in/manojmareedu)
