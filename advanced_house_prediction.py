# ==================================================
# ADVANCED HOUSE PRICE PREDICTION PROJECT
# ==================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==================================================
# LOAD DATASET
# ==================================================

print("\nLoading Dataset...\n")

# Read CSV File
data = pd.read_csv("Housing.csv")

# Display First 5 Rows
print(data.head())

# ==================================================
# DATA PREPROCESSING
# ==================================================

binary_columns = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea'
]

# Convert yes/no into 1/0
for column in binary_columns:
    data[column] = data[column].map({
        'yes': 1,
        'no': 0
    })

# Convert furnishing status into numbers
data['furnishingstatus'] = data['furnishingstatus'].map({
    'furnished': 2,
    'semi-furnished': 1,
    'unfurnished': 0
})

# ==================================================
# CORRELATION HEATMAP
# ==================================================

plt.figure(figsize=(12, 8))

sns.heatmap(
    data.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Feature Correlation Heatmap")

plt.show()

# ==================================================
# FEATURES & TARGET
# ==================================================

X = data.drop('price', axis=1)
y = data['price']

# ==================================================
# FEATURE SCALING
# ==================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# ==================================================
# TRAIN MODEL
# ==================================================

model = LinearRegression()

model.fit(X_train, y_train)

# ==================================================
# PREDICTIONS
# ==================================================

y_pred = model.predict(X_test)

# ==================================================
# MODEL PERFORMANCE
# ==================================================

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(f"\nMean Squared Error : {mse}")
print(f"R2 Score           : {r2}")

# ==================================================
# ACTUAL VS PREDICTED TABLE
# ==================================================

results = pd.DataFrame({
    'Actual Price': y_test,
    'Predicted Price': y_pred
})

print("\n========== SAMPLE PREDICTIONS ==========")

print(results.head(10))

# ==================================================
# GRAPH 1: ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(10, 6))

plt.scatter(y_test, y_pred, color='blue')

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.grid(True)

plt.show()

# ==================================================
# GRAPH 2: ERROR DISTRIBUTION
# ==================================================

errors = y_test - y_pred

plt.figure(figsize=(10, 6))

sns.histplot(
    errors,
    bins=30,
    kde=True,
    color='red'
)

plt.title("Prediction Error Distribution")

plt.xlabel("Prediction Error")

plt.show()

# ==================================================
# GRAPH 3: FEATURE IMPORTANCE
# ==================================================

coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.coef_
})

coefficients = coefficients.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=coefficients,
    palette='viridis'
)

plt.title("Feature Importance")

plt.xlabel("Importance")
plt.ylabel("Features")

plt.show()

# ==================================================
# CUSTOM HOUSE PRICE PREDICTION
# ==================================================

print("\n========== CUSTOM HOUSE PRICE PREDICTION ==========")

try:
    area = float(input("Enter Area: "))
    bedrooms = int(input("Enter Bedrooms: "))
    bathrooms = int(input("Enter Bathrooms: "))
    stories = int(input("Enter Stories: "))

    mainroad = int(input("Main Road? (1=yes,0=no): "))
    guestroom = int(input("Guest Room? (1=yes,0=no): "))
    basement = int(input("Basement? (1=yes,0=no): "))
    hotwaterheating = int(input("Hot Water Heating? (1=yes,0=no): "))
    airconditioning = int(input("Air Conditioning? (1=yes,0=no): "))

    parking = int(input("Parking Spaces: "))

    prefarea = int(input("Preferred Area? (1=yes,0=no): "))

    furnishingstatus = int(
        input("Furnishing Status (0=unfurnished,1=semi,2=furnished): ")
    )

    custom_data = np.array([[
        area,
        bedrooms,
        bathrooms,
        stories,
        mainroad,
        guestroom,
        basement,
        hotwaterheating,
        airconditioning,
        parking,
        prefarea,
        furnishingstatus
    ]])

    # Scale Input
    custom_data_scaled = scaler.transform(custom_data)

    # Predict
    predicted_price = model.predict(custom_data_scaled)

    print(f"\n🏠 Predicted House Price: {predicted_price[0]:,.2f}")

except Exception as e:
    print("\nError:", e)