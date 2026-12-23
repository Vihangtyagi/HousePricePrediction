# Bengaluru House Price Predictor

A small website that predicts house prices in Bengaluru. You enter the location, area type, area, bedrooms, bathrooms and balconies, and it shows an estimated price in lakhs.

## How it works

1. **pandas** cleans the data: it removes duplicates and missing values, and turns "2 BHK" into 2.
2. **scikit-learn** trains a Random Forest model on 80% of the houses and tests it on the other 20%.
3. **Streamlit** shows the website.
4. **n8n** saves each prediction in a table (only in `app_n8n.py`).

## Files

| File | What it is |
|---|---|
| `app.py` | The website |
| `app_n8n.py` | The website, which also sends each prediction to n8n |
| `Bengaluru_House_Data.csv` | The dataset |
| `n8n_workflow.json` | The n8n workflow, ready to import |
| `requirements.txt` | The libraries needed |

## Run it

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Use it with n8n (optional)

This part runs on your own computer, with your own n8n. The website works without it.

1. Start n8n on port 5678. With Docker:

   ```
   docker run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
   ```

2. Open `http://localhost:5678`, create a workflow and import `n8n_workflow.json`.
3. Publish the workflow.
4. Run `python -m streamlit run app_n8n.py` and click **Predict price**.
5. In n8n, open **Data tables** and then `predictions` to see the saved row. The table is created automatically.

If your n8n uses a different address, change `N8N_URL` in `app_n8n.py`.

The app does not ask for any personal information. Predictions are saved only in your own n8n.

## Result

Tested on 20% of the houses, which the model did not see while learning:

| Version | Average error | Middle (median) error | R2 score |
|---|---|---|---|
| First version, without location | 32.1 lakhs | 14.4 lakhs | 0.53 |
| **Current version** | **26.8 lakhs** | **11.2 lakhs** | **0.68** |

What improved it: adding location and area type, and training on the log of the price.

Half of the predictions are within about 11 lakhs. The average is higher because a few very expensive houses are hard to predict.

## Data

[Bengaluru House Price Data on Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)

Uploaded to Kaggle by AmitabhaChakraborty. License: CC0 (Public Domain).

## Note

This is a student learning project made with help from AI. Do not use it for real buying decisions.
