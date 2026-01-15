import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from models import SLP_OVR, MLPFromScratch
from utils import accuracy_score, simple_classification_report, one_hot

#Load data set
dataSet = load_iris()

X = dataSet.data
y = dataSet.target

print("Classes:", dataSet.target_names)
print("X shape:", X.shape)
print("y unique values:", np.unique(y))

X_sel = X[:, [2, 3]] #Selected features

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sel) #Transform selected features into scaler

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=16, stratify=y
)

def MaxAccurracySLP(learning_rates, epochs_list):
    max_acc = 0
    max_combine = None

    for lr in learning_rates:
        for ep in epochs_list:
            tmp = SLP_OVR(lr=lr, epochs=ep, random_state=16)
            tmp.fit(X_train, y_train)
            acc = accuracy_score(y_test, tmp.predict(X_test))

            # Track best combination
            if acc > max_acc:
                max_acc = acc
                max_combine = {"learning_rate": lr, "epoch": ep}

            print(f"lr={lr}, epochs={ep}, acc={acc:.3f}")
            print("-" * 120)

    print("\nBest combination:", max_combine, f"with accuracy={max_acc:.3f}")

    BestSLP = SLP_OVR(lr=max_combine["learning_rate"], epochs=max_combine["epoch"], random_state=16)
    return max_combine , BestSLP

def MaxAccurracyMLP(learning_rates, epochs_list, input_dim, output_dim):
    y_train_oh = one_hot(y_train, output_dim)
    max_acc = 0
    max_combine = None

    for lr in learning_rates:
        for ep in epochs_list:
            mlp_tmp = MLPFromScratch(input_dim=input_dim, hidden_dim=32, output_dim=output_dim, lr=lr, epochs=ep)
            mlp_tmp.fit(X_train, y_train_oh)
            y_pred_tmp = mlp_tmp.predict(X_test)
            acc = accuracy_score(y_test, y_pred_tmp)

            # Track best combination
            if acc > max_acc:
                max_acc = acc
                max_combine = {"learning_rate": lr, "epoch": ep}

            print(f"lr={lr}, epochs={ep}, acc={acc:.3f}")
            print("-" * 120)

    print("\nBest combination:", max_combine, f"with accuracy={max_acc:.3f}")

    BestMLP = MLPFromScratch(input_dim=input_dim, hidden_dim=32, output_dim=output_dim, lr=max_combine["learning_rate"], epochs=max_combine["epoch"])
    return max_combine, BestMLP

if __name__ == "__main__":

    learning_rates = [0.001, 0.01, 0.05]
    epochs_list = [50, 100, 200, 300]

    print("\n===== SLP (One-vs-Rest Perceptron) RESULTS =====")

    # SLP RUN
    best_slp_combine, slp = MaxAccurracySLP(learning_rates, epochs_list)

    slp.fit(X_train, y_train)
    y_pred = slp.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report, cm, labels = simple_classification_report(y_test, y_pred)

    print("SLP Test Accuracy:", acc)
    print("Labels:", labels)
    print("Confusion Matrix:\n", cm)
    print("Report:", report)

    print("\n===== MLP RESULTS =====")



    # MLP RUN
    y_train_oh = one_hot(y_train, len(dataSet.target_names))

    input_dim = X_sel.shape[1]
    output_dim = y_train_oh.shape[1]

    best_mlp_combine, mlp = MaxAccurracyMLP(
        learning_rates, epochs_list, input_dim, output_dim
    )

    mlp.fit(X_train, y_train_oh)
    y_pred = mlp.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report, cm, labels = simple_classification_report(y_test, y_pred)

    print("\nMLP Test Accuracy:", acc)
    print("Labels:", labels)
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)
