# Import libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score,mean_squared_error
# Load dataset (you can replace this with your own  CSV file)

# Feature selection
X =np.array([[1000],[1500],[2000],[2500]])
y = np.array([10,15,20,25])# target variable
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.50,random_state=0)
# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)
# Make predictions
y_pred = model.predict(X_test)
# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mse=mean_squared_error(y_test,y_pred)
print("Mean Absolute Error:", mae)
print("R² Score:", r2)
print(f"mean squared value(MSE):{mse}")
# Predicting a new value (optional)
new_input =np.array([[3000]]) 
prediction = model.predict(new_input)
print("Predicted :", prediction[0])
