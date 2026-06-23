import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale data for Linear & Ridge
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Linear Regression": (LinearRegression(), X_train_scaled, X_test_scaled),
    "Ridge Regression": (Ridge(), X_train_scaled, X_test_scaled),
    "Decision Tree": (DecisionTreeRegressor(random_state=42), X_train, X_test)
}

results = []

for name, (model, train_x, test_x) in models.items():
    model.fit(train_x, y_train)
    pred = model.predict(test_x)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results.append([name, rmse, r2])

# Display results
result = pd.DataFrame(results, columns=["Model", "RMSE", "R2 Score"])
print(result)

# Plot
plt.bar(result["Model"], result["R2 Score"])
plt.title("Model Comparison")
plt.ylabel("R2 Score")
plt.show()