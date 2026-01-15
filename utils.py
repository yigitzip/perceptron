import numpy as np
from collections import Counter
def accuracy_score(y_true, y_pred):
    #Accuracy score calculation
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return (y_true == y_pred).mean()

def confusion_matrix(y_true, y_pred, labels=None):
    #Create confusion matrix
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm, labels

def simple_classification_report(y_true, y_pred):
    #General report
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm, labels = confusion_matrix(y_true, y_pred, labels)

    precisions, recalls, f1s = [], [], []

    for i, _ in enumerate(labels):
        tp = cm[i, i]                               # true positive
        fp = cm[:, i].sum() - tp                    # false positive
        fn = cm[i, :].sum() - tp                    # false negative
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    report = {
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
        "support": Counter(y_true)
    }
    return report, cm, labels

def one_hot(y, num_classes):
    # One-hot encoding
    oh = np.zeros((y.shape[0], num_classes))
    oh[np.arange(y.shape[0]), y] = 1
    return oh