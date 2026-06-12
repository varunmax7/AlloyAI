# ALLOYAI — Creep Life Prediction for Aircraft Turbine Alloys

> **Harvard CS50P Final Project** | Neural Network from Scratch | No ML Frameworks

**Video Demo:** https://youtu.be/RFaJXg9dqtI  
**Author:** Ramavath Varun — [LinkedIn](https://linkedin.com/in/ramavathvarun) · [GitHub](https://github.com/varunmax7)

---

## Overview

**AlloyAI** is a machine learning system that predicts the **rupture life** of aircraft turbine alloys under high-temperature creep conditions. Built entirely from first principles — no TensorFlow, PyTorch, or scikit-learn — this project implements backpropagation, gradient descent, and custom evaluation metrics manually using only NumPy and Pandas.

The system models the complex non-linear relationship between alloy composition, stress, temperature, and fatigue life — a key problem in aerospace materials engineering.

---

## Features

- 🧠 **Custom neural network from scratch** — manual backpropagation, gradient descent, Xavier initialization
- 📐 **Custom preprocessing** — MinMaxScaler, train/test split, all hand-coded
- 📊 **Domain-specific dataset** — 195 real-world turbine alloy creep samples
- 📈 **Visualization** — parity plots and error distribution histograms
- 📝 **Performance reporting** — auto-saves results to `model_results.txt`
- 🧪 **Comprehensive test suite** — 7 pytest tests, all passing

---

## Results

| Metric | Value |
|---|---|
| **R² Score** | 0.91 – 0.95 |
| **MAE** | ~54 hours |
| **Epochs** | 500 |
| **Architecture** | 4 → 64 → 32 → 1 |
| **Dataset Size** | 195 samples |

**Sample Prediction:**
```
Input:  stress=650 MPa, temperature=580°C, Al=0.89 wt%, Ti=1.78 wt%
Output: Predicted Rupture Life ≈ 591–924 hours
```

---

## Project Structure

```
AlloyAI/
├── project.py            # Full implementation (neural net, metrics, training)
├── test_project.py       # 7 pytest tests covering all components
├── requirements.txt      # numpy, pandas, matplotlib, pytest
├── creep_data.csv        # 195-row turbine alloy creep dataset
├── model_results.txt     # Auto-generated performance report
└── performance_plots.png # Parity plot + error distribution
```

---

## Neural Network Architecture

```
Input Layer:   4 neurons  (stress, temperature, Al %, Ti %)
Hidden Layer 1: 64 neurons (Tanh activation)
Hidden Layer 2: 32 neurons (Tanh activation)
Output Layer:   1 neuron  (ReLU — prevents negative life predictions)
```

**Training Details:**
- Loss: Mean Squared Error (MSE)
- Optimizer: Gradient Descent with backpropagation
- Weight Init: Xavier Uniform
- Validation Split: 20%

---

## Quick Start

```bash
# Clone and navigate
git clone https://github.com/varunmax7/AlloyAI.git
cd AlloyAI

# Set up virtual environment
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the model
python project.py

# Run tests
pytest test_project.py -v
```

---

## Implementation Highlights

### Manual MinMaxScaler
```python
class MinMaxScaler:
    def fit_transform(self, X):
        self.min_vals = np.min(X, axis=0)
        self.scale_ = np.max(X, axis=0) - self.min_vals
        return (X - self.min_vals) / self.scale_
```

### Custom Backpropagation
```python
def backward(self, X, y):
    output_error = self.activations[-1] - y
    delta = output_error * relu_derivative(self.z_values[-1])
    for i in range(len(self.weights) - 2, -1, -1):
        delta = np.dot(delta, self.weights[i+1].T) * tanh_derivative(self.z_values[i])
    # Update weights via gradient descent
```

### Make Predictions
```python
from project import MinMaxScaler, load_data, train_model
import pandas as pd

X, y = load_data("creep_data.csv")
x_scaler = MinMaxScaler()
X_scaled = x_scaler.fit_transform(X)
model, _ = train_model(X_scaled, y.values.reshape(-1, 1))

# Predict for a new alloy
sample = pd.DataFrame([[650, 580, 0.25, 1.2]], columns=["stress", "temperature", "Al", "Ti"])
prediction = model.predict(x_scaler.transform(sample))
```

---

## Scientific Basis

Creep rupture life modeled using four key metallurgical parameters:

| Feature | Unit | Description |
|---|---|---|
| Stress | MPa | Applied mechanical load |
| Temperature | °C | Operating temperature |
| Al content | wt% | Aluminum — precipitation strengthener |
| Ti content | wt% | Titanium — solid solution strengthener |

Based on principles of:
- **Dislocation creep mechanisms** (power-law creep)
- **Precipitation strengthening** (γ' phase in Ni-based superalloys)
- **Thermal activation energy** (Arrhenius-type temperature dependence)

---

## Test Suite

```bash
pytest test_project.py -v
```
```
test_project.py::test_minmax_scaler       PASSED ✅
test_project.py::test_train_test_split    PASSED ✅
test_project.py::test_metrics             PASSED ✅
test_project.py::test_load_data           PASSED ✅
test_project.py::test_train_model         PASSED ✅
test_project.py::test_save_results        PASSED ✅
test_project.py::test_full_workflow       PASSED ✅
7 passed in 0.38s
```

---

## Requirements

```
numpy>=1.26.0
pandas>=2.0.0
matplotlib>=3.7.0
pytest>=7.0.0
```

---

## About the Author

**Ramavath Varun** — AI/ML Full Stack Developer at MGIT, Hyderabad  
5× National Hackathon Winner | Harvard CS50 Scholar | ML Intern @ Vrittify & FloodGuard

> *"AlloyAI demonstrates that neural networks can be built entirely from mathematical first principles — no black-box frameworks needed."*

- 🔗 [GitHub](https://github.com/varunmax7)
- 🔗 [LinkedIn](https://linkedin.com/in/ramavathvarun)

---

*Thank you for this wonderful CS50P course — Harvard edX.*
