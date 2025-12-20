import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load data
data = pd.read_csv("SelfPracticeSalary_Data.csv")

# Create scalers
X_scaler = MinMaxScaler()
Y_scaler = MinMaxScaler()

# Scale data
X = X_scaler.fit_transform(data[['YearsExperience']])
Y = Y_scaler.fit_transform(data[['Salary']])

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Model
model = Sequential([
    Dense(1, input_shape=(1,), activation='linear')
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, Y_train, epochs=100, batch_size=1, verbose=0)

# Save model (new Keras format)
model.save("salary_model.keras")

# Save scalers
joblib.dump(X_scaler, "x_scaler.pkl")
joblib.dump(Y_scaler, "y_scaler.pkl")

print("✅ Model and scalers saved successfully")
