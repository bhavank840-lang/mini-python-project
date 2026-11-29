# Crop Recommendation System (corrected project)

## Important missing input
The uploaded source files did not include the training dataset
`dataset/Crop_recommendation.csv`. Add your original dataset before training.
The CSV must contain: `N, P, K, temperature, humidity, ph, rainfall, label`.

## Setup (Windows)
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model
```powershell
python train_model.py
```
This creates `models/crop_model.pkl`.

## Run the website
```powershell
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## What was corrected
- Flask no longer crashes at import/startup just because the model file is absent.
- File paths are based on the project directory, not the current terminal directory.
- Training checks for the dataset, required columns, missing/nonnumeric values, and insufficient class counts.
- Training and prediction use the same seven named features in the same order.
- Added the three Flask HTML templates referenced by the application.
- Added clear error pages/messages for unavailable model and invalid form input.

## Note
The project is structurally repaired, but a real model cannot be trained or verified
until the original dataset is supplied. The accuracy will depend on that dataset.
