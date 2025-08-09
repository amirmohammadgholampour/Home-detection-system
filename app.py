# Import libraries 
import numpy as np 
import pandas as pd 
from matplotlib import pyplot as plt 
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split 
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Reading dataset 
df = pd.read_csv("homePrice.csv") 
df = df[["Area", "Address", "Room", "Parking", "Warehouse", "Elevator", "Price"]]

# Cleaning data: 1.Address 2.Area > 1500 
df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
df = df.dropna(subset=["Address"]) 
df = df[df["Area"] < 1500]

# Convert boolean data to number
df["Parking"] = df["Parking"].astype(str).str.strip().str.lower().map({"true": 1, "false": 0})
df["Warehouse"] = df["Warehouse"].astype(str).str.strip().str.lower().map({"true": 1, "false": 0})
df["Elevator"] = df["Elevator"].astype(str).str.strip().str.lower().map({"true": 1, "false": 0})

# Split data 
features = ["Area", "Room", "Parking", "Warehouse", "Elevator", "Address"]
X = df[features]
Y = df["Price"].values

train_x_val, test_x, train_y_val, test_y = train_test_split(X, Y, test_size=0.2, random_state=42)
train_x, x_val, train_y, y_val = train_test_split(train_x_val, train_y_val, test_size=0.25, random_state=42)

# Target encoding
global_mean = df["Price"].mean()
address_stats = df.groupby("Address")["Price"].agg(["mean", "count"])

# smoothing factor: higher → closer to global mean
m = 10
address_stats["smoothed"] = (address_stats["count"] * address_stats["mean"] + m * global_mean) / (address_stats["count"] + m)

# map to dataframe
df["Address_encoded"] = df["Address"].map(address_stats["smoothed"])

# Split data 
features = ["Area", "Room", "Parking", "Warehouse", "Elevator", "Address_encoded"]
X = df[features]
Y = df["Price"].values

train_x_val, test_x, train_y_val, test_y = train_test_split(X, Y, test_size=0.2, random_state=42)
train_x, x_val, train_y, y_val = train_test_split(train_x_val, train_y_val, test_size=0.25, random_state=42)

# Polynomial feature 
poly = PolynomialFeatures(degree=2) 
x_poly_train = poly.fit_transform(train_x)
x_poly_val = poly.transform(x_val)
x_poly_test = poly.transform(test_x)

# Train our model
linear_model = LinearRegression()
train_model = linear_model.fit(x_poly_train, train_y)

# Test our model 
test_model_val = linear_model.predict(x_poly_val)
test_model = linear_model.predict(x_poly_test)

# Model Evaluation 
R2 = r2_score(test_y, test_model)
mae = mean_absolute_error(test_y, test_model)
mse = mean_squared_error(test_y, test_model)

print("Validation R2:", r2_score(y_val, test_model_val))
print("Validation MAE:", mean_absolute_error(y_val, test_model_val))
print("Validation MSE:", mean_squared_error(y_val, test_model_val))

print(f"R2: {R2}\nMAE: {mae}\nMSE: {mse}")

# Plot our model 
plt.figure(figsize=[8,5])
plt.scatter(test_y, test_model, color="blue", alpha=0.5)
plt.plot([test_y.min(), test_y.max()], [test_y.min(), test_y.max()], 'r--')
plt.show()