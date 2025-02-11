import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from mlflow.tracking import MlflowClient

# Set MLflow tracking URI
mlflow.set_tracking_uri("http://localhost:4800")

# Initialize MLflow experiment
mlflow.set_experiment("Classification_Models_Comparison")

# Prepare data (assuming data is already loaded)

# Determine if the weakest link belongs to upper or lower body

df_aimo = pd.read_csv("/home/jello/Study/DataIntense/Project_in_data_intensive/ML/Assignemnt3/AimoScore_WeakLink_big_scores.csv")  # Replace with your file path
df_weaklink = pd.read_csv("/home/jello/Study/DataIntense/Project_in_data_intensive/ML/Assignemnt3/ScoreAndWeakLinks.csv")  # Replace with your file path
df = df_aimo.merge(df_weaklink, on="ID")

# Define the 14 weak link columns (replace with actual column names from df_weaklink)
weak_link_cols = [
    "ForwardHead", "LeftArmFallForward", "RightArmFallForward",
    "LeftShoulderElevation", "RightShoulderElevation",
    "ExcessiveForwardLean", "LeftAsymmetricalWeightShift", "RightAsymmetricalWeightShift",
    "LeftKneeMovesInward", "RightKneeMovesInward", "LeftKneeMovesOutward", "RightKneeMovesOutward",
    "LeftHeelRises", "RightHeelRises"
]

# Define upper body weak links (replace with actual upper body columns)
upper_body_cols = [
    "ForwardHead", "LeftArmFallForward", "RightArmFallForward",
    "LeftShoulderElevation", "RightShoulderElevation"
]
df["Weakest_Link"] = df[weak_link_cols].idxmax(axis=1)
df["Weakest_Link_Region"] = df["Weakest_Link"].apply(
    lambda x: "Upper Body" if x in upper_body_cols else "Lower Body"
)

# Drop the 14 weak link columns (they should not be used as predictors)
df_final = df.drop(columns=weak_link_cols)

# Display the first few rows of the processed data
print(df_final.head())


def merge_similar_classes(classes):
    mapping = {}
    for cls in classes:
        # Remove 'Right' or 'Left' prefixes
        cls_stripped = cls.replace('Right', '').replace('Left', '')
        if cls_stripped not in mapping:
            mapping[cls] = cls_stripped
    return mapping





# Save the df_final DataFrame to a new CSV file
df_final.to_csv("processed_weakest_link_data.csv", index=False)
data = pd.read_csv('processed_weakest_link_data.csv')
newData = data.drop(['SCORE','AimoScore', 'Date', 'ID', 'Weakest_Link_Region', 'EstimatedScore'], axis='columns')
newData


y = newData['Weakest_Link']  # Categorical target column

unique_classes = y.unique()
class_mapping = merge_similar_classes(unique_classes)
y = y.replace(class_mapping)

X = newData.iloc[:, 0:40]

print(X.head())




X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Set MLflow tracking URI and experiment
mlflow.set_tracking_uri("http://localhost:4800")
mlflow.set_experiment("Weakest_Link_Prediction")

best_accuracy = 0.0
champion_model = None

# Define models with their configurations
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

for model_name, model in models.items():
    with mlflow.start_run():
        # Train model
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision_w = precision_score(y_test, y_pred, average='weighted')
        recall_w = recall_score(y_test, y_pred, average='weighted')
        f1_w = f1_score(y_test, y_pred, average='weighted')
        precision_m = precision_score(y_test, y_pred, average='macro')
        recall_m = recall_score(y_test, y_pred, average='macro')
        f1_m = f1_score(y_test, y_pred, average='macro')

        # Log parameters
        mlflow.log_param("model_type", model_name)
        mlflow.log_params(model.get_params())

        # Log metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision_weighted": precision_w,
            "recall_weighted": recall_w,
            "f1_weighted": f1_w,
            "precision_macro": precision_m,
            "recall_macro": recall_m,
            "f1_macro": f1_m
        })

        # Log test data as artifact
        test_data = X_test.copy()
        test_data['Weakest_Link'] = y_test
        test_data.to_csv('test_data.csv', index=False)
        mlflow.log_artifact('test_data.csv')

        # Log model
        logged_model = mlflow.sklearn.log_model(model, "model")

        # Update champion model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            champion_model = logged_model

# Register and alias the best model
if champion_model and champion_model.run_id:
    model_uri = f"runs:/{champion_model.run_id}/model"
    registered_model = mlflow.register_model(model_uri, "ChampionModel")

    client = MlflowClient()
    client.set_registered_model_alias(
        name="ChampionModel",
        alias="weakest_link_champion",
        version=registered_model.version
    )
    print(f"Champion model registered with alias 'weakest_link_champion' (version {registered_model.version})")
else:
    print("No valid models trained.")

