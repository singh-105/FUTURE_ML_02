import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# --- 1. SETTINGS ---
# Back to the 6 Clean Features
selected_features = [
    'Age', 
    'Gender', 
    'spotify_usage_period', 
    'spotify_subscription_plan', 
    'preferred_listening_content', 
    'fav_music_genre'
]
target = 'premium_sub_willingness'

print("1. Loading Data...")
df = pd.read_csv('data/Spotify_data.csv')

# --- 2. PREPARING DATA ---
encoders = {}
df_subset = df[selected_features].copy()

for col in df_subset.columns:
    if df_subset[col].dtype == 'object':
        le = LabelEncoder()
        df_subset[col] = le.fit_transform(df_subset[col].astype(str))
        encoders[col] = le

y = LabelEncoder().fit_transform(df[target])
X = df_subset

# --- 3. TRAIN MODEL ---
print("2. Training Model...")
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X, y)

# --- 4. SAVE ---
print("3. Saving Model...")
joblib.dump(model, 'models/churn_model.pkl')
joblib.dump(encoders, 'models/encoders.pkl')

print("Done! Simplified Model Restored.")