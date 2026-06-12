import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import time

# --- File Paths ---
DATA_FILE = "creep_data.csv"
RESULTS_FILE = "model_results.txt"
PLOT_FILE = "performance_plots.png"

# --- Manual MinMaxScaler Implementation ---
class MinMaxScaler:
    def __init__(self):
        self.min_vals = None
        self.max_vals = None
        self.scale_ = None

    def fit(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        self.min_vals = np.min(X, axis=0)
        self.max_vals = np.max(X, axis=0)
        self.scale_ = self.max_vals - self.min_vals
        # Avoid division by zero
        self.scale_[self.scale_ == 0] = 1
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        return (X - self.min_vals) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled):
        return X_scaled * self.scale_ + self.min_vals

# --- Manual Train-Test Split ---
def train_test_split(X, y, test_size=0.25, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    else:
        # Use current time as seed for truly random splits
        np.random.seed(int(time.time() * 1000) % 2**32)

    n_samples = len(X)
    n_test = int(n_samples * test_size)

    # Create random indices
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test

# --- Manual Metrics Implementation ---
def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

# --- Activation Functions ---
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def sigmoid(x):
    # Clip x to prevent overflow
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

# --- Neural Network Implementation ---
class NeuralNetwork:
    def __init__(self, layers, learning_rate=0.01, random_seed=None):
        self.layers = layers
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        self.activations = []
        self.z_values = []

        # Set random seed for weight initialization
        if random_seed is not None:
            np.random.seed(random_seed)
        else:
            # Use current time for truly random initialization
            np.random.seed(int(time.time() * 1000) % 2**32)

        # Initialize weights and biases with Xavier initialization
        for i in range(len(layers) - 1):
            # Xavier initialization for better convergence with actual data
            limit = np.sqrt(6.0 / (layers[i] + layers[i+1]))
            w = np.random.uniform(-limit, limit, (layers[i], layers[i+1]))
            b = np.random.uniform(-0.1, 0.1, (1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, X):
        self.activations = [X]
        self.z_values = []

        current_input = X

        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(current_input, w) + b
            self.z_values.append(z)

            # Apply activation function
            if i < len(self.weights) - 1:  # Hidden layers use tanh
                a = tanh(z)
            else:  # Output layer uses ReLU for positive predictions
                a = relu(z)

            self.activations.append(a)
            current_input = a

        return current_input

    def backward(self, X, y):
        m = X.shape[0]
        deltas = []

        # Calculate output layer error (last layer) - with ReLU activation
        output_error = self.activations[-1] - y
        delta_output = output_error * relu_derivative(self.z_values[-1])
        deltas.append(delta_output)

        # Backpropagate errors through hidden layers
        for i in range(len(self.weights) - 2, -1, -1):
            delta = np.dot(deltas[-1], self.weights[i+1].T) * tanh_derivative(self.z_values[i])
            deltas.append(delta)

        # Reverse deltas to match layer order
        deltas.reverse()

        # Update weights and biases
        for i in range(len(self.weights)):
            dw = np.dot(self.activations[i].T, deltas[i]) / m
            db = np.mean(deltas[i], axis=0, keepdims=True)

            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db

    def train(self, X, y, epochs=500, validation_split=0.2):
        # Split data for validation with random seed based on current time
        np.random.seed(int(time.time() * 1000) % 2**32)
        n_val = int(len(X) * validation_split)
        indices = np.random.permutation(len(X))
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]

        X_train, X_val = X[train_indices], X[val_indices]
        y_train, y_val = y[train_indices], y[val_indices]

        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            # Forward pass
            train_pred = self.forward(X_train)

            # Calculate loss (MSE)
            train_loss = np.mean((train_pred - y_train)**2)
            train_losses.append(train_loss)

            # Backward pass
            self.backward(X_train, y_train)

            # Validation loss
            val_pred = self.predict(X_val)
            val_loss = np.mean((val_pred - y_val)**2)
            val_losses.append(val_loss)

            # Print progress every 100 epochs
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")

        return {'train_loss': train_losses, 'val_loss': val_losses}

    def predict(self, X):
        return self.forward(X)

# --- Data Loading ---
def load_data(filepath=DATA_FILE):
    """Load and preprocess creep data."""
    data = pd.read_csv(filepath)
    X = data[["stress", "temperature", "Al", "Ti"]]
    y = data["rupture_life"]
    return X, y

# --- Model Training ---
def train_model(X_train, y_train):
    """Build and train the ANN model."""
    # Network architecture: 4 inputs -> 64 -> 32 -> 1 output
    model = NeuralNetwork([4, 64, 32, 1], learning_rate=0.01)
    history = model.train(X_train, y_train, epochs=500, validation_split=0.2)
    return model, history

# --- Save Results ---
def save_results(content, filename=RESULTS_FILE):
    """Save model results to a text file."""
    with open(filename, 'w') as f:
        f.write(content)
    print(f"\nResults saved to {filename}")

# --- Main Execution ---
if __name__ == "__main__":
    # Initialize results log
    results_log = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results_log.append(f"MODEL TRAINING RESULTS - {timestamp}\n{'='*40}\n")

    # Load and preprocess data
    print("Loading data...")
    X, y = load_data()

    # Check data statistics for adaptive preprocessing
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"Y statistics: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}")

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    X_scaled = x_scaler.fit_transform(X)
    y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1))

    # Train-test split (no fixed random state - changes with each run)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.25
    )

    # Train model
    print("Training neural network...")
    model, history = train_model(X_train, y_train)

    # Sample prediction with realistic aircraft turbine alloy input
    sample_input = pd.DataFrame([[650, 580, 0.89, 1.78]], columns=X.columns)
    sample_scaled = x_scaler.transform(sample_input)
    prediction_scaled = model.predict(sample_scaled)
    prediction = y_scaler.inverse_transform(prediction_scaled)[0][0]
    results_log.append(f"Sample Prediction:\n- Input: {sample_input.iloc[0].to_dict()}\n- Predicted Life: {prediction:.1f} hours\n")

    # Model evaluation
    y_pred_scaled = model.predict(X_test)
    y_pred_actual = y_scaler.inverse_transform(y_pred_scaled)
    y_test_actual = y_scaler.inverse_transform(y_test)

    mae = mean_absolute_error(y_test_actual.flatten(), y_pred_actual.flatten())
    r2 = r2_score(y_test_actual.flatten(), y_pred_actual.flatten())
    results_log.append(f"Model Performance:\n- MAE: {mae:.2f} hours\n- R²: {r2:.2f}\n")

    # --- Visualization ---
    plt.figure(figsize=(15, 5))

    # 1. Parity Plot
    plt.subplot(1, 2, 1)
    plt.scatter(y_test_actual, y_pred_actual, alpha=0.6, color='blue')
    plt.plot([y_test_actual.min(), y_test_actual.max()],
             [y_test_actual.min(), y_test_actual.max()], 'r--', lw=2)
    plt.xlabel("Experimental Life (hours)", fontsize=12)
    plt.ylabel("Predicted Life (hours)", fontsize=12)
    plt.title(f"Parity Plot\nMAE: {mae:.2f} hours | R²: {r2:.2f}", fontsize=14)
    plt.grid(True, alpha=0.3)

    # 2. Error Distribution
    plt.subplot(1, 2, 2)
    errors = y_pred_actual.flatten() - y_test_actual.flatten()
    plt.hist(errors, bins=20, color='green', edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--')
    plt.xlabel("Prediction Error (hours)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Error Distribution", fontsize=14)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300)
    plt.close()

    # Save results
    save_results('\n'.join(results_log))

    # Print final results
    print('\n'.join(results_log))
