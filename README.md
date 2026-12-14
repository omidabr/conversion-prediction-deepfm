# Conversion prediction for product recommendations (DeepFM, Wide & Deep, XGBoost)

A recommender for sponsored products has to decide which product ad to show first. At its core is a model that scores each candidate with the probability that a click turns into a sale. This project builds and compares four such models on real ad-click data from Criteo: logistic regression, XGBoost, Wide & Deep and DeepFM. The two neural models are written from scratch in PyTorch.

**History:** started as a group project in the Machine Learning course at Sharif University of Technology (2022); I rebuilt and completed it in 2026.

## Question

Given a click on a product ad, how well can we predict whether it leads to a purchase? And do deep models built for recommendation (Wide & Deep, DeepFM) beat simpler ones?

## Data

A 100,000-click sample of the [Criteo Sponsored Search Conversion Log](https://ailab.criteo.com/criteo-sponsored-search-conversion-log-dataset/) (Tallis and Yadav, 2018), covering about 36 hours. 13.7% of clicks led to a sale. Almost every column is a hashed ID: device, advertiser, country, product, brand, category levels and so on. Details and licence are in [`data/README.md`](data/README.md).

**Leakage checks.** Three columns were removed because they reveal the outcome:
- `SalesAmountInEuro` and `time_delay_for_conversion` only exist after a sale.
- `product_price` is recorded for 12,784 of the 13,661 sales but for none of the 86,339 other clicks. Keeping it gives an AUC of 0.99, a sign of leakage rather than of a good model.

`user_id` was also left out: 96,766 of the 100,000 clicks come from different users, so per-user collaborative filtering isn't possible with this sample. The task is therefore conversion prediction, which is the scoring step of a recommender.

## Method

- **Features:** 14 categorical fields, encoded on the training period only (values seen fewer than 5 times become "rare"), plus 4 numeric features: past-week clicks on the product (log, with a missing flag), number of words in the product title, and hour of the click.
- **Time-based split**, as in production: the earliest 70% of clicks for training, the next 10% for validation (hyperparameters and early stopping), and the last 20% for the final test.
- **Models:**
  - Logistic regression on one-hot features (regularisation chosen on validation)
  - XGBoost with native categorical splits and early stopping
  - Wide & Deep (Cheng et al., 2016): a linear part plus a neural network on learnt embeddings
  - DeepFM (Guo et al., 2017): a linear part, a factorization machine for all pairwise field interactions, and a neural network, all sharing the same embeddings
- The neural models use 16-dimensional embeddings, hidden layers of 128 and 64 units, dropout 0.3 and the Adam optimiser. Each is trained with 5 random seeds and the predictions are averaged.
- **Evaluation** on the test period: AUC, log loss, a paired bootstrap (1,000 resamples) for differences between models, and the sale rate by decile of predicted score.

## Results (test period: 20,000 clicks)

| Model | Test AUC | 95% CI | Test log loss |
|---|---|---|---|
| Constant (training sale rate) | 0.500 | – | 0.409 |
| Logistic regression | 0.733 | 0.724–0.743 | 0.365 |
| XGBoost | 0.728 | 0.719–0.738 | 0.367 |
| Wide & Deep | **0.736** | 0.726–0.746 | 0.365 |
| DeepFM | **0.736** | 0.726–0.746 | **0.364** |

![ROC curves](figures/roc_curves.png)

- **All models rank clicks far better than chance.** The tenth of clicks that DeepFM scores highest converts at 36.9%, which is 2.6 times the average of 14.2%. The bottom tenth converts at 1.3%.
- **The deep models add only a little.** DeepFM beats logistic regression by about +0.003 AUC (bootstrap 95% interval +0.000 to +0.005) and XGBoost by +0.008 (+0.004 to +0.012). With 70,000 training clicks and mostly one-off users and products, the extra interactions DeepFM can learn pay off only slightly; part of the gain also comes from averaging five training runs. On the full Criteo log (16 million clicks) the comparison could come out differently.
- **Leakage checks mattered more than model choice:** one leaking column would have pushed the AUC from 0.73 to 0.99.

![Sale rate by predicted-score decile](figures/deciles_deepfm.png)

**Limitations:** the sample covers only 36 hours, users almost never repeat, and the features are hashed, so the results can't say which product attributes drive purchases.

## Repository structure

```
├── data/
│   ├── criteo_conversion_sample.csv   # 100,000 clicks (CC BY-NC-SA 4.0, © Criteo)
│   └── README.md                      # source, licence, column descriptions
├── figures/                           # ROC curves, decile chart
├── notebooks/
│   └── conversion_prediction.ipynb    # full analysis with outputs
├── src/
│   ├── features.py                    # cleaning, time split, encoding
│   └── models.py                      # Wide & Deep, DeepFM, training loop (PyTorch)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/conversion_prediction.ipynb
```

The whole notebook runs in about 1–2 minutes on a laptop CPU. Results are reproducible with the fixed seeds (tested with Python 3.13, pandas 3.0, scikit-learn 1.9, XGBoost 3.4, PyTorch 2.15).

## References

- Tallis, M. and Yadav, P. (2018). Reacting to Variations in Product Demand: An Application for Conversion Rate (CR) Prediction in Sponsored Search. arXiv:1806.08211.
- Cheng, H.-T. et al. (2016). Wide & Deep Learning for Recommender Systems. *DLRS 2016*.
- Guo, H. et al. (2017). DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. *IJCAI 2017*.

## Tools

Python (pandas, NumPy, scikit-learn, XGBoost, PyTorch, matplotlib), Jupyter
