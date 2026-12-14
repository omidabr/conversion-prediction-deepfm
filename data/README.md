# Data: Criteo Sponsored Search Conversion Log (sample)

`criteo_conversion_sample.csv` is a 100,000-row sample of the **Criteo Sponsored Search Conversion Log**, released by Criteo AI Lab. Each row is one click on a product ad that was shown after a user searched online; `Sale` says whether the click led to a purchase.

- Source: https://ailab.criteo.com/criteo-sponsored-search-conversion-log-dataset/
- Reference: Tallis, M. and Yadav, P. (2018). *Reacting to Variations in Product Demand: An Application for Conversion Rate (CR) Prediction in Sponsored Search.* arXiv:1806.08211.
- Licence: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). © Criteo. This sample is shared under the same licence, unchanged.

The full dataset covers 90 days and about 16 million clicks. This sample covers about 36 hours (time stamps are shifted by Criteo and show 3–4 August 2020).

## Columns

| Column | Meaning | Used in the model? |
|---|---|---|
| `Sale` | 1 if the click led to a purchase | target |
| `SalesAmountInEuro` | value of the purchase (-1 if none) | no: only known after a sale |
| `time_delay_for_conversion` | time from click to purchase (-1 if none) | no: only known after a sale |
| `product_price` | price of the product | no: in this sample it is recorded almost only for clicks that led to a sale |
| `click_timestamp` | time of the click | used for the time split and the hour of day |
| `nb_clicks_1week` | clicks on the product in the past week | yes (log, plus missing flag) |
| `product_age_group`, `product_gender`, `product_brand` | product attributes (hashed) | yes |
| `product_category(1)` … `product_category(7)` | product category levels (hashed) | levels 1–6; level 7 is always missing |
| `product_country`, `product_id`, `product_title` | product information (hashed; the title is a list of hashed words) | country and ID yes; title as its number of words |
| `device_type`, `audience_id`, `partner_id` | device, audience segment, advertiser (hashed) | yes |
| `user_id` | user (hashed) | no: 96,766 of the 100,000 clicks come from different users |

`-1` marks a missing value throughout.
