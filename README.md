# Used Car Deal Finder: CatBoost vs. LightGBM

**Author:** Shamikh Ahsan

Can machine learning predict a used car's fair market price from its listing, and flag cars listed well below what they're worth?

I run a wholesale auto brokerage, where finding underpriced inventory is a big part of the job. This project trains two gradient boosting models on about 426,000 Craigslist used-car listings, compares them, and uses the better one as a **deal finder**.

## Results

| Model | Avg error (MAE) | RMSE | R² | Train time |
|---|---|---|---|---|
| Baseline (median by make + age) | $6,013 | $9,431 | 0.55 | — |
| CatBoost | $2,761 | $5,040 | 0.87 | ~456 s |
| **LightGBM** | **$2,665** | **$4,945** | **0.88** | **~9 s** |

- Both models cut the baseline's average error by more than half.
- LightGBM was slightly more accurate and about 50 times faster to train. CatBoost was still improving when it hit its 2,000-iteration limit.
- The biggest drivers of price were model year, mileage and the specific model.
- The deal finder flagged **4,166 of 36,243 test listings (11.5%)** priced at least 20% below the predicted fair price, all with clean titles.

## What's in this repo

| File | What it is |
|---|---|
| `Used_Car_Deal_Finder.ipynb` | The full project: cleaning, exploration, both models, comparison and the deal finder (already run, so outputs show on GitHub) |
| `CatBoost_Tutorial.pptx` | Slides from the CatBoost tutorial video |
| `requirements.txt` | Python libraries needed |

## Data

[Used Cars Dataset](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) by Austin Reese on Kaggle: Craigslist listings scraped in spring 2021. The file is too large for this repo, so download it and save `vehicles.csv` in the same folder as the notebook.

After cleaning (removing junk prices, impossible mileage, pre-1990 cars, "parts only" titles and duplicates), 241,615 listings remain.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Used_Car_Deal_Finder.ipynb
```

Then run all cells. On the full dataset, CatBoost takes several minutes to train on a laptop.

## Method

1. Clean the data and fill missing categories with "unknown"
2. Add features: car age and miles per year
3. Train on log(price) so errors are proportional for cheap and expensive cars
4. Split 70% train / 15% validation / 15% test, with early stopping on validation
5. **CatBoost:** categorical columns passed in directly (ordered target statistics, symmetric trees)
6. **LightGBM:** categorical columns as pandas `category` type (leaf-wise tree growth)
7. Compare on the test set, then flag listings 20%+ below predicted fair price

## Limitations

- Listing price is the asking price, not the final sale price
- Craigslist includes scams and typos, so very large "discounts" need a human check
- The data is a 2021 snapshot, and the market has changed since
- No vehicle history data (accidents, number of owners)
