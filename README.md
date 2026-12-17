# 🚢 Titanic Survival Predictor (Streamlit)

InternCircle · Project 05 · Data Science & AI

An interactive web app that wraps the Decision Tree classifier from Project 4. Choose a passenger's ticket class,
sex, age and fare, press **Predict**, and see the estimated chance of survival.

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (inputs, validation, prediction display, friendly error messages) |
| `model.joblib` | The saved, trained model (`DecisionTreeClassifier`, max_depth=4) |
| `train_model.py` | Re-creates `model.joblib` using the same settings as the Project 4 notebook |
| `requirements.txt` | Packages needed to run/deploy the app |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501.

If you see a "model could not be loaded" message (different scikit-learn version), run
`pip install seaborn` then `python train_model.py` to recreate `model.joblib`, and set the
`scikit-learn==` line in `requirements.txt` to the version you used (`pip show scikit-learn`).

## Deploy for free on Streamlit Community Cloud
1. Create a **public** GitHub repository and upload every file in this folder (including `model.joblib`).
2. Go to https://streamlit.io/cloud and sign in with GitHub.
3. Click **Create app**, choose your repository, branch `main`, and main file `app.py`.
4. Click **Deploy**. After a minute you get a public `https://<name>.streamlit.app` link.
5. Open that link on your phone and take a screenshot of a prediction.

## How it works
- `@st.cache_resource` loads the model once instead of on every click.
- Sliders and the selectbox have fixed limits (age 1-80, fare 0-520); `validate_inputs()` double-checks them.
- On **Predict**, a one-row DataFrame is built in the same column order as training
  (`pclass, sex, age, fare`; sex is 1 = female, 0 = male), then `predict_proba` gives the survival probability,
  shown with `st.metric`.
- A missing or unreadable model file shows a friendly message instead of an error trace.

## Model facts and limits
Trained on 714 Titanic passengers with known age; about 80% accuracy on unseen passengers (baseline 59%).
It is a learning exercise on a historical dataset, not advice. No personal data is collected.
