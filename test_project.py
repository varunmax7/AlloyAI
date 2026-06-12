import pytest
import numpy as np
import pandas as pd
from project import (
    MinMaxScaler,
    train_test_split,
    mean_absolute_error,
    r2_score,
    load_data,
    train_model,
    save_results
)

# Test data for non-file dependent functions
TEST_DATA = np.array([
    [512.346, 498.215, 0.385, 0.921, 725.413],
    [765.228, 615.437, 0.165, 1.284, 58.332],
    [687.441, 558.326, 0.192, 1.356, 378.915]
])

# --- Test MinMaxScaler ---
def test_minmax_scaler():
    """Test the MinMaxScaler implementation"""
    scaler = MinMaxScaler()
    test_data = np.array([[1, 2], [3, 4], [5, 6]])

    # Test fit_transform
    scaled = scaler.fit_transform(test_data)
    assert np.allclose(scaled.min(axis=0), 0)
    assert np.allclose(scaled.max(axis=0), 1)

    # Test inverse_transform
    original = scaler.inverse_transform(scaled)
    assert np.allclose(original, test_data)

# --- Test train_test_split ---
def test_train_test_split():
    """Test the custom train_test_split function"""
    X = np.arange(100).reshape(25, 4)
    y = np.arange(25)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    assert len(X_train) == 20
    assert len(X_test) == 5
    assert len(y_train) == 20
    assert len(y_test) == 5
    assert not set(y_test).intersection(set(y_train))  # No overlap

# --- Test metrics ---
def test_metrics():
    """Test the custom metrics implementations"""
    y_true = np.array([3, -0.5, 2, 7])
    y_pred = np.array([2.5, 0.0, 2, 8])

    # Test MAE
    mae = mean_absolute_error(y_true, y_pred)
    assert pytest.approx(mae, 0.1) == 0.5

    # Test R²
    r2 = r2_score(y_true, y_pred)
    assert pytest.approx(r2, 0.01) == 0.948

# --- Test data loading ---
def test_load_data(tmp_path):
    """Test the data loading function"""
    # Create a temporary CSV file
    d = tmp_path / "sub"
    d.mkdir()
    test_file = d / "test_data.csv"
    test_file.write_text("""stress,temperature,Al,Ti,rupture_life
512.346,498.215,0.385,0.921,725.413
765.228,615.437,0.165,1.284,58.332""")

    X, y = load_data(test_file)
    assert X.shape == (2, 4)
    assert len(y) == 2
    assert list(X.columns) == ["stress", "temperature", "Al", "Ti"]

# --- Test model training ---
def test_train_model():
    """Test the model training function with simple data"""
    X_train = np.random.rand(100, 4)
    y_train = np.random.rand(100, 1)

    model, history = train_model(X_train, y_train)

    # Verify model can make predictions
    preds = model.predict(X_train[:5])
    assert preds.shape == (5, 1)

    # Verify training history was recorded
    assert 'train_loss' in history
    assert len(history['train_loss']) > 0

# --- Test results saving ---
def test_save_results(tmp_path):
    """Test the save_results function"""
    d = tmp_path / "sub"
    d.mkdir()
    test_file = d / "test_results.txt"

    save_results("Test content", filename=test_file)

    assert test_file.read_text() == "Test content"

# --- Integration test ---
def test_full_workflow(tmp_path):
    """Test the full workflow with synthetic data"""
    # Create test data
    X = np.random.rand(100, 4)
    y = np.random.rand(100, 1)

    # Test scaling
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    assert X_scaled.min() >= 0
    assert X_scaled.max() <= 1

    # Test train/test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
    assert len(X_train) > len(X_test)

    # Test model training
    model, _ = train_model(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape

    # Test metrics
    mae = mean_absolute_error(y_test, preds)
    assert mae >= 0

    r2 = r2_score(y_test, preds)
    assert r2 <= 1  # R² can be negative but shouldn't exceed 1
