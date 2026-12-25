# Test Accuracy Comparison: Neural Network vs. Softmax Regression

## Reported test accuracy

| Model | Test accuracy | Test macro F1 |
|:---|---:|---:|
| Softmax regression (Lab 4 / Part A) | **66.0%** (0.660) | 0.678 |
| NumPy neural network (Part B) | **72.7%** (0.727) | 0.719 |

The Part B neural network uses the architecture `57 → 32 ReLU → 16 ReLU → 10 softmax`, trained with cross-entropy loss, backpropagation, mini-batch gradient descent, and early stopping. The softmax regression baseline from Part A uses multinomial logistic regression on 33 PCA components.

## Comparison and comments

- **Overall test performance:** The neural network improves test accuracy by **6.7 percentage points** over softmax regression (72.7% vs. 66.0%) and also has a higher macro F1 score (0.719 vs. 0.678). This suggests better overall classification and a better balance across genres.
- **Validation performance:** On the validation set, both models perform almost identically: the neural network reaches 68.9% accuracy and 0.680 macro F1, while softmax regression reaches 68.9% accuracy and 0.681 macro F1. Therefore, the test-set advantage of the neural network is not clearly visible on validation.
- **Why the neural network can do better:** Softmax regression is a linear classifier on the PCA features, so it can only learn linear decision boundaries. The neural network adds two ReLU hidden layers, allowing it to learn nonlinear feature interactions. It also uses all 57 standardized audio features instead of 33 PCA components.
- **Overfitting and generalization:** The neural network reaches 85.0% training accuracy but only 68.9% validation accuracy, a gap of about 16 percentage points. This indicates some overfitting; early stopping keeps the best validation weights, but the model still fits the training set much more closely than unseen data. Softmax regression has a much smaller validation–test gap (68.9% vs. 66.0%), suggesting more stable generalization.
- **Harder genres:** Both models confuse genres with overlapping audio characteristics such as blues, rock, country, and reggae. The neural network improves on several of these (for example, blues F1 0.560 vs. 0.375, rock F1 0.615 vs. 0.513, and reggae F1 0.667 vs. 0.588), while softmax regression remains stronger on some easier or well-separated classes such as classical (F1 1.000 vs. 0.938).
- **Comparison caveat:** The two results come from different feature pipelines (33 PCA components vs. all 57 features) and the saved test reports have different per-class support (Part A has uneven test class counts, while Part B reports 15 samples per genre). The comparison is therefore indicative of overall performance, but a strict comparison would evaluate both models on the same stratified test split.

