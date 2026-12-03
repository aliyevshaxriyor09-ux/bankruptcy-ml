# Predicting Company Bankruptcy from Financial Ratios

Machine Learning and Data Analytics coursework (6COSC017C-n), Westminster International University in Tashkent.

## Project summary
Binary classification of Polish companies as bankrupt or non-bankrupt from 64 financial ratios.
The main challenge is severe class imbalance (about 4.8% bankrupt), so the project compares
imbalance-handling methods (none, class weights, SMOTE, random undersampling) and judges models
with recall, precision, F1, ROC-AUC and PR-AUC instead of accuracy. It also studies the trade-off
between catching bankruptcies and raising false alarms by tuning the decision threshold.

## Dataset
- **Polish Companies Bankruptcy Data**, UCI Machine Learning Repository
  (Zieba, Tomczak and Tomczak, 2016), CC BY 4.0.
- https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data
- Five ARFF files (`1year.arff` to `5year.arff`) for five forecasting horizons, about 43,000 companies in total.

## Repository structure
```
├── notebook.ipynb          # full analysis: EDA, preparation, models, evaluation
├── app.py                  # Streamlit app, home page
├── pages/                  # Streamlit pages: exploration, preprocessing, training, evaluation
├── utils.py                # shared code for the app
├── data/                   # raw ARFF files and the cleaned dataset used by the app
├── requirements.txt        # pinned dependencies
├── LICENSE                 # MIT
└── README.md
```

## Setup
1. Install Python 3.10 or newer.
2. Create and activate a virtual environment (optional but recommended).
3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```

## Run the notebook
```
jupyter notebook notebook.ipynb
```
Run the cells from top to bottom. The raw `.arff` files must be in the `data/` folder.
Training the three tuned models takes roughly 10 to 20 minutes.

## Run the Streamlit app
```
streamlit run app.py
```
Pages: data exploration, preprocessing choices, model training and inference, evaluation.
The app uses `data/polish_clean.csv.gz`, which the notebook creates in its last section.

Deployed app: https://bankruptcy-ml-ahvzfdxpwyx9atfaqb4ijk.streamlit.app/Evaluation

## Method in brief
- Removed 401 duplicate rows and dropped `Attr37` (44% missing).
- Median imputation and robust scaling, fitted on the training data only.
- Added `n_missing` and `liabilities_exceed_assets` features.
- Stratified 80/20 train/test split (`random_state=42`).
- Models: Logistic Regression, Random Forest, Gradient Boosting, tuned with randomised search
  and 3-fold cross-validation on average precision.
- Final model: Gradient Boosting without resampling, with a decision threshold of 0.218
  chosen by cross-validation on the training data only.

## Limitations
Results come from a single train/test split, and similar companies from different horizon files
may appear in both parts. See the report for the full discussion and ethical considerations.

## Licence
Code released under the MIT licence. The dataset is licensed separately under CC BY 4.0.

## Reproducibility
- Pinned dependencies: `requirements.txt` (pip) and `uv.lock` (native lock file).
- With uv: `pip install uv`, then `uv sync` and `uv run streamlit run app.py`.
- With Docker: `docker build -t bankruptcy-ml .` then `docker run -p 8501:8501 bankruptcy-ml`.
