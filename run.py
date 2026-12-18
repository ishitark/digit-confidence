"""Compare digit classifiers and evaluate a validation-selected review policy."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV


def split(x, y):
    return train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)


def choose_threshold(prob, labels):
    confidence = prob.max(axis=1)
    correct = prob.argmax(axis=1) == labels
    for threshold in np.arange(0, 101) / 100:
        keep = confidence >= threshold
        if keep.mean() >= 0.5 and correct[keep].mean() >= 0.99:
            return threshold
    raise ValueError("Validation targets infeasible")


def report(name, probability, labels, threshold=0):
    keep = probability.max(axis=1) >= threshold
    predicted = probability.argmax(axis=1)
    errors = np.sum(predicted[keep] != labels[keep])
    accuracy = 1 - errors / keep.sum() if keep.any() else float("nan")
    print(f"{name:22} | {keep.sum():3}/{len(labels)} | {accuracy:.2%} | {errors}")


def main():
    x, y = load_digits(return_X_y=True)
    train, test, labels, truth = split(x / 16, y)
    train, valid, labels, targets = split(train, labels)
    baseline = LogisticRegression(max_iter=1500).fit(train, labels)
    model = CalibratedClassifierCV(SVC(), cv=5).fit(train, labels)
    cutoff = choose_threshold(model.predict_proba(valid), targets)
    print(f"Train {len(train)}, validation {len(valid)}, test {len(test)}, cutoff {cutoff:.2f}")
    print("Model                  | Accepted | Accuracy | Errors")
    report("Logistic regression", baseline.predict_proba(test), truth)
    for noise in [0, 0.25]:
        noisy = np.clip(test + np.random.default_rng(42).normal(0, noise, test.shape), 0, 1)
        probability = model.predict_proba(noisy)
        report(f"SVM noise={noise}", probability, truth)
        report(f"Review policy {noise}", probability, truth, cutoff)


if __name__ == "__main__":
    main()
