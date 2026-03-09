import pandas as pd
import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
FEATURES = joblib.load("features.pkl")

input_row = {
    "fav_number": 342,
    "statuses_count": 35,
    "followers_count": 21,
    "friends_count": 255,
    "favourites_count": 0,
    "listed_count": 0,
    "default_profile": 1,
    "default_profile_image": 0,
    "geo_enabled": 0,
    "profile_use_background_image": 1,
    "profile_background_tile": 0,
    "utc_offset": 0,
    "protected": 0,
    "verified": 0
}

df = pd.DataFrame([input_row])

for col in FEATURES:
    if col not in df:
        df[col] = 0

df = df[FEATURES]

df_scaled = scaler.transform(df)

pred = model.predict(df_scaled)[0]
proba = model.predict_proba(df_scaled)[0][pred]

print("\n Prediction:", pred)   
print(" Confidence:", round(proba * 100, 2), "%")
