# When should a digit classifier ask for help?

A digit reader can send uncertain images to a reviewer. This experiment measures how many mistakes that avoids and how many images a reviewer would need to handle.

## Decision rule

Train logistic regression and a radial-basis SVM on the same stratified training split. Calibrate the SVM with five-fold cross-validation inside that split. On a separate validation split, choose the lowest confidence threshold in steps of 0.01 that reaches 99% accuracy while accepting at least half the examples.

Freeze the threshold and evaluate on clean test images, then repeat with Gaussian noise (standard deviation 0.25 on pixels scaled to 0–1, clipped to that range). Both evaluations use the same underlying images. Accuracy and error counts refer only to accepted predictions.

## Results

~~~text
Train 1010, validation 337, test 450, cutoff 0.63
Model                  | Accepted | Accuracy | Errors
Logistic regression    | 450/450 | 96.89% | 14
SVM noise=0            | 450/450 | 98.44% | 7
Review policy 0        | 432/450 | 99.31% | 3
SVM noise=0.25         | 450/450 | 95.33% | 21
Review policy 0.25     | 418/450 | 96.17% | 16
~~~

On clean images, reviewing 18 of 450 cases removed four of seven automatic errors. With noise, 32 cases went to review and 16 automatic errors remained. The same confidence threshold failed to preserve the validation target under noise.

## Reproduce

Use Python 3.14 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest
python run.py
```

The [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) ships with the library. It contains 1,797 grayscale images, each 8 × 8 pixels. The experiment uses seed 42 for splitting and corruption.

## Limits

The validation target is a selection rule, not a guarantee on new inputs. Synthetic noise tests one type of shift. Before using this policy on scanned forms, evaluate on unseen writers and real scans, then choose a review budget based on the cost of errors.
