import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv("dataset.csv.csv")
print("Columns in dataset:", df.columns)

# CHANGE THESE IF YOUR COLUMN NAMES ARE DIFFERENT
X = df[['daily_screen_time_hours', 'sleep_duration_hours']]
y = df['stress_level']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved as model.pkl")