import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

print("🔄 Loading dataset...")

# Correct path (run from root folder)
DATA_PATH = 'dataset/parkinsons.csv'

if not os.path.exists(DATA_PATH):
    raise Exception("❌ Dataset not found! Check dataset/parkinsons.csv")

# Load dataset
data = pd.read_csv(DATA_PATH)

print("✅ Dataset loaded successfully!")

# Drop unnecessary column
if 'name' in data.columns:
    data = data.drop('name', axis=1)

# Target variable
if 'status' not in data.columns:
    raise Exception("❌ 'status' column not found in dataset")

y = data['status']
X = data.drop('status', axis=1)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("🤖 Training model...")

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Create model folder if not exists
os.makedirs('model', exist_ok=True)

# Save model
joblib.dump(model, 'model/model.pkl')

print("✅ Model trained and saved successfully!")