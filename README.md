# Toyota used car price analysis

**Manojkumar Reddy Varimadugu** · Python, pandas, NumPy, Matplotlib, Seaborn, SciPy and scikit-learn

Do hybrid Toyotas cost more than petrol cars of a similar age, engine size and mileage? This project compares listing prices, explores fuel economy and builds a separate table of vehicle features.

[Read the notebook](Toyota_Analysis_Executed.ipynb) · [View the Python script](toyota_analysis.py)

## Results from 6,738 listings

| Measure | Result |
|---|---:|
| Median listing price | £10,795 |
| Hybrid median (2,043 listings) | £16,490 |
| Petrol median (4,087 listings) | £8,998 |
| Mileage vs price (Pearson r) | −0.298 |

The median hybrid listing cost £7,492 more than the median petrol listing. In a separate linear regression comparing cars of the same registration year, engine size and mileage, the estimated average difference was £2,184. These are different measures. Neither establishes that hybrid technology caused the difference.

I retained 39 possible duplicate rows because the data lacks unique listing IDs. I treated six zero engine sizes as missing and kept 21 observations above 150 MPG for review.

![Price and fuel type](charts/fuel_prices.png)

To investigate differences in vehicle mix, I compare medians within registration years and fit a linear regression with year, engine size and mileage as controls. The adjusted coefficient measures an association. Model and trim differences could still explain part of the gap. Welch’s test compares group means, not medians.

![Histograms](charts/distributions.png)

Price and mileage have long right tails. MPG shows the strongest positive skew of the five plotted variables. I compare log and square-root transformations because a log transformation can shift the skew too far in the opposite direction.

<details><summary>Correlation matrix and transformation plots</summary>

![Pearson correlations](charts/correlations.png)
![Log transformations](charts/transforms.png)

</details>

## Run locally

Use Python 3.11 or 3.12. The dataset is included as `toyota.csv`. Source: [100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) on Kaggle. Its required headers are:

```text
model,year,price,transmission,mileage,fuelType,tax,mpg,engineSize
```

Prices and tax are in GBP, mileage in miles and engine size in litres. Fuel labels for the comparison are Petrol and Hybrid.

```bash
python -m pip install -r requirements.txt
python toyota_analysis.py
```

Alternatively, open Toyota_Analysis_Executed.ipynb in Jupyter and run all cells from the project directory.

## Data decisions

- Flag possible duplicates without deleting them because there is no unique listing ID. Treat zero engine size as missing and retain high MPG observations for review.
- Use available pairs for correlations and complete cases for regression. Missing values can change the sample across comparisons.
- Estimate age relative to the newest registration year. Use a minimum of one year for average mileage and leave undefined price-per-mile values missing.
- Results are written to `outputs/`. The file `exploration_only.csv` includes price-derived variables. Keep these out of price prediction. The separate `features.csv` contains encoded predictors and may still require imputation. For predictive evaluation, fit preprocessing on training data only.

## Further plots

![Mileage and price](charts/mileage_price.png)

![Engine size and MPG](charts/engineSize_mpg.png)
