- Classification task with imbalanced data

## steps

### 1. Bootstrap Sampling
- Created 5 bootstrap samples from training data

```python
n_bootstrap_samples = 5
bootstrap_samples = []
for i in range(n_bootstrap_samples):
    X_boot, y_boot = resample(X_train, y_train, replace=True, random_state=42+i)
    bootstrap_samples.append((X_boot, y_boot))
```

### 2. Class Imbalance Handling
- Implemented Random Oversampling
- Integrated into pipeline with imblearn

```python
# Apply ROS within pipeline
steps.append(('oversample', RandomOverSampler(random_state=42)))
```

### 3. Feature Engineering
- Explored three feature approaches:
  - Original features
  - Polynomial features (degree=2)
  - Selected polynomial features (top 50%)
- Feature selection with SelectKBest using f_classif

```python
# Feature transformation
if feature_set in ['polynomial', 'polynomial_selected']:
    steps.append(('poly', PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)))

if feature_set == 'polynomial_selected':
    # Keep 50% of polynomial features
    .....
    steps.append(('select', SelectKBest(f_classif, k=k_poly)))
```

### 4. Ensemble Methods
- Base estimators:
  - Logistic Regression
  - Linear Discriminant Analysis
  - K-Nearest Neighbors
  - Random Forest
- Ensemble strategies:
  - Voting Classifier (soft voting)
  - Stacking Classifier with LogisticRegression as meta-learner

```python
base_estimators = [
    ('lr', LogisticRegression(max_iter=400, random_state=42)),
    ('lda', LinearDiscriminantAnalysis()),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42))  
]

ensemble_methods = {
    'voting': VotingClassifier(estimators=base_estimators, voting='soft'),
    'stacking': StackingClassifier(
                    estimators=base_estimators,
                    final_estimator=LogisticRegression(),
                    )
}
```

### 5. Evaluation Strategy
- 3-fold cross-validation on each bootstrap sample
- Calculated weighted metrics: accuracy, precision, recall, F1
- Averaged results across all bootstrap iterations
- Performance stability measured with standard deviation

## Results

### Classification 
Multiple combinations of feature engineering and ensemble methods were evaluated.

**Best Performer: Polynomial Selected Features + Stacking Ensemble**
- Accuracy: 0.7763 (±0.0108)
- Precision: 0.7923 (±0.0112)
- Recall: 0.7713 (±0.0108)
- F1 Score: 0.7694 (±0.0107)


```Final Classification Report:
                              precision    recall  f1-score   support

        ExcessiveForwardLean       0.56      0.50      0.53        20
                 ForwardHead       0.70      0.70      0.70        23
          LeftArmFallForward       0.61      0.79      0.69       126
 LeftAsymmetricalWeightShift       0.47      0.47      0.47        15
               LeftHeelRises       0.00      0.00      0.00         1
         LeftKneeMovesInward       0.00      0.00      0.00         1
        LeftKneeMovesOutward       0.40      0.20      0.27        10
       LeftShoulderElevation       0.33      0.08      0.13        12
         RightArmFallForward       0.63      0.55      0.59        94
RightAsymmetricalWeightShift       0.00      0.00      0.00         4
              RightHeelRises       1.00      1.00      1.00         1
        RightKneeMovesInward       0.00      0.00      0.00         9
       RightKneeMovesOutward       0.93      0.91      0.92        55
      RightShoulderElevation       0.46      0.52      0.49        50

                    accuracy                           0.63       421
                   macro avg       0.43      0.41      0.41       421
                weighted avg       0.60      0.63      0.61       421
```
### Regression 
R²: 0.7625
RMSE: 0.1191
MAE: 0.0865

### 6. Test Coverage
![Screenshot_7.png](reports/img/Screenshot_7.png)
![Screenshot_8.png](reports/img/Screenshot_8.png)
### 7. Weekly progress
![Figure_1.png](reports/Figure_1.png)