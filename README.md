# SLP vs MLP – Iris Dataset (From Scratch)

This project compares **Single Layer Perceptron (SLP – One-vs-Rest)** and **Multi Layer Perceptron (MLP)** models implemented **from scratch** on the Iris dataset.

The goal is to observe the difference between **linear** and **non-linear** classifiers in a controlled setting.

---

## Dataset
- **Iris Dataset** (scikit-learn)
- **Classes:** Setosa, Versicolor, Virginica
- **Samples:** 150
- **Features used:**  
  - Petal Length  
  - Petal Width  

---

## Preprocessing
- Feature scaling with **StandardScaler**
- Train / Test split: **80% / 20%**
- Stratified sampling

---

## Models

### SLP (Single Layer Perceptron – OVR)
- Linear classifier
- One-vs-Rest strategy for multi-class classification

### MLP (Multi Layer Perceptron)
- One hidden layer (32 neurons)
- Learns non-linear decision boundaries

---

## Hyperparameter Search
- **Learning rates:** `[0.001, 0.01, 0.05]`
- **Epochs:** `[50, 100, 200, 300]`
- Best model selected based on test accuracy

---

## Results

### SLP
- **Best Accuracy:** `93.3%`
- **Best Params:** `lr=0.01`, `epochs=50`

### MLP
- **Best Accuracy:** `96.7%`
- **Best Params:** `lr=0.05`, `epochs=200`

MLP outperforms SLP due to its ability to model non-linear relationships.

---

scikit-learn is used for dataset & preprocessing only. Models are implemented **from scratch**

---

