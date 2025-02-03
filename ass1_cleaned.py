# %%
import pandas as pd
import numpy as np
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.sklearn

# %%
# Load data (replace 'movement_data.csv' with your file path)
data = pd.read_csv('movement_data.csv', decimal=',')
print("Data loaded successfully. Shape:", data.shape)

# Drop the EstimatedScore column
data = data.drop('EstimatedScore', axis=1)

# Remove duplicate features
data = data.T.drop_duplicates().T
print("Data after dropping duplicates. Shape:", data.shape)

# Display the first few rows
data.head()

# %%
# Correlation with AimoScore
corr_matrix = data.corr()
aimo_corr = corr_matrix['AimoScore'].sort_values(ascending=False)

# Plot feature correlations
plt.figure(figsize=(10, 8))
sns.barplot(x=aimo_corr.values[1:], y=aimo_corr.index[1:])
plt.title('Feature Correlations with AimoScore')
plt.show()

# %%
def preprocess_variant1(X):
    """Base preprocessing: no changes."""
    return X

def preprocess_variant2(X_train, y_train):
    """Remove outliers using Z-score."""
    z_scores = np.abs(stats.zscore(X_train))
    filtered = (z_scores < 3).all(axis=1)
    return X_train[filtered], y_train[filtered]

def preprocess_variant3(X):
    """Combine symmetric features by taking the maximum value."""
    X_proc = X.copy()
    
    # Define symmetric pairs (FMS and NASM)
    fms_pairs = [
        ('No_4_Angle_Deviation', 'No_6_Angle_Deviation'),
        ('No_5_Angle_Deviation', 'No_7_Angle_Deviation'),
        ('No_8_Angle_Deviation', 'No_11_Angle_Deviation'),
        ('No_9_Angle_Deviation', 'No_12_Angle_Deviation'),
        ('No_10_Angle_Deviation', 'No_13_Angle_Deviation'),
    ]
    nasm_pairs = [
        ('No_1_NASM_Deviation', 'No_2_NASM_Deviation'),
        ('No_4_NASM_Deviation', 'No_5_NASM_Deviation'),
        ('No_8_NASM_Deviation', 'No_9_NASM_Deviation'),
        ('No_11_NASM_Deviation', 'No_12_NASM_Deviation'),
        ('No_13_NASM_Deviation', 'No_14_NASM_Deviation'),
        ('No_15_NASM_Deviation', 'No_16_NASM_Deviation'),
        ('No_18_NASM_Deviation', 'No_19_NASM_Deviation'),
    ]
    
    # Combine pairs by max value
    for col1, col2 in fms_pairs + nasm_pairs:
        if col1 in X_proc.columns and col2 in X_proc.columns:
            X_proc[f'Sym_{col1}_{col2}'] = X_proc[[col1, col2]].max(axis=1)
            X_proc = X_proc.drop([col1, col2], axis=1)
    
    return X_proc

# %%
# Split data
X = data.drop('AimoScore', axis=1)
y = data['AimoScore']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Set the MLflow tracking URI
mlflow.set_tracking_uri("http:212.85.84.91:4800")
# Initialize MLflow
mlflow.set_experiment("AimoScore_Prediction")

best_rmse = float('inf')
best_run_id = None

# Model configurations
models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=1.0)
}

# Train models
for model_name, model in models.items():
    for variant in ['variant1', 'variant2', 'variant3']:
        with mlflow.start_run() as run:
            # Preprocessing
            if variant == 'variant1':
                X_tr = preprocess_variant1(X_train)
                X_te = preprocess_variant1(X_test)
                y_tr = y_train.copy()
            elif variant == 'variant2':
                X_tr, y_tr = preprocess_variant2(X_train, y_train)
                X_tr = preprocess_variant1(X_tr)
                X_te = preprocess_variant1(X_test)
            else:
                X_tr = preprocess_variant3(X_train)
                X_te = preprocess_variant3(X_test)
                y_tr = y_train.copy()
            
            # Check for valid features
            if X_tr.shape[1] == 0:
                print(f"Skipping {model_name}_{variant} (no features)")
                continue
            
            # Scaling
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr)
            X_te_scaled = scaler.transform(X_te)
            
            # Train model
            model.fit(X_tr_scaled, y_tr)
            y_pred = model.predict(X_te_scaled)
            
            # Metrics
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Log parameters and metrics
            mlflow.log_params({
                'model': model_name,
                'variant': variant,
                **model.get_params()
            })
            mlflow.log_metrics({
                'rmse': rmse,
                'mae': mae,
                'r2': r2
            })
            
            # Log model
            mlflow.sklearn.log_model(model, artifact_path=f"{model_name}_{variant}")
            
            # Track best model
            if rmse < best_rmse:
                best_rmse = rmse
                best_run_id = run.info.run_id

# Register best model
if best_run_id:
    mlflow.register_model(f"runs:/{best_run_id}/model", "ChampionModel")
    print(f"Champion model registered from run {best_run_id} with RMSE: {best_rmse}")
else:
    print("No valid models trained.")

