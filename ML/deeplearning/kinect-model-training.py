# Cell 1: Imports and Setup
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
import warnings
warnings.filterwarnings('ignore')
from tensorflow.keras import backend as K

# Import Keras Tuner for hyperparameter optimization
from kerastuner.tuners import RandomSearch, Hyperband
from kerastuner.engine.hyperparameters import HyperParameters
import time
from tensorflow.keras.callbacks import TensorBoard
from datetime import datetime

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def load_data_from_manual_labels(uncut_folder, labels_file, window_size=5):
    """Load data using manually labeled start/stop frames"""
    X_windows = []
    y_class = []
    y_proximity = []
    video_frames = []
    
    # Load manual labels
    labels_df = pd.read_csv(labels_file)
    
    # Get list of uncut CSV files
    uncut_files = [f for f in os.listdir(uncut_folder) if f.endswith('.csv')]
    
    for file_name in uncut_files:
        # Get video_id to find matching label
        video_id = file_name.split('.')[0]  # e.g., 'A1' from 'A1.csv'
        uncut_file_path = os.path.join(uncut_folder, file_name)
        
        # Find matching label
        label_row = labels_df[labels_df['video_id'] == video_id]
        
        if len(label_row) == 0:
            print(f"Warning: No label found for {video_id}")
            continue
        
        try:
            # Load uncut data
            uncut_df = pd.read_csv(uncut_file_path)
            
            # Get start and stop frames from labels
            start_f = label_row['start_frame'].values[0]
            stop_f = label_row['stop_frame'].values[0]
            
            print(f"Processing {video_id}: start={start_f}, stop={stop_f}, frames={len(uncut_df)}")
            
            # Create sliding windows
            for i in range(len(uncut_df) - window_size + 1):
                window = uncut_df.iloc[i:i+window_size]
                
                # Extract features (exclude FrameNo)
                window_features = window.iloc[:, 1:].values.astype(float)
                X_windows.append(window_features)
                
                # Determine center frame and its FrameNo
                center_idx = i + window_size // 2
                center_frame_no = uncut_df.iloc[center_idx]['FrameNo']
                
                # Track video_id and frame number
                video_frames.append((video_id, center_frame_no))
                
                # Assign class label
                if center_frame_no == start_f:
                    class_label = 1  # Start frame
                elif center_frame_no == stop_f:
                    class_label = 2  # Stop frame
                else:
                    class_label = 0  # Regular frame
                
                # Calculate proximity score
                if class_label > 0:  # Already an exact boundary
                    proximity = 1.0
                else:
                    # Distance to nearest boundary
                    dist_to_start = abs(center_frame_no - start_f)
                    dist_to_stop = abs(center_frame_no - stop_f)
                    min_dist = min(dist_to_start, dist_to_stop)
                    
                    # Apply proximity scoring
                    if min_dist <= 9:
                        proximity = 1.0 - (min_dist * 0.1)
                    else:
                        proximity = 0.0
                
                y_class.append(class_label)
                y_proximity.append(proximity)
        
        except Exception as e:
            print(f"Error processing {file_name}: {e}")
    
    return np.array(X_windows), np.array(y_class), np.array(y_proximity), video_frames


def add_engineered_features(X_windows):
    """Add engineered features with emphasis on lower body for squat detection in 3D data"""
    num_windows = X_windows.shape[0]
    window_size = X_windows.shape[1]
    
    # Reshape features to explicitly separate joints
    X_engineered = []
    
    # Define joint indices
    HEAD = 0
    LEFT_SHOULDER = 1
    LEFT_ELBOW = 2
    RIGHT_SHOULDER = 3
    RIGHT_ELBOW = 4
    LEFT_HAND = 5
    RIGHT_HAND = 6
    LEFT_HIP = 7
    RIGHT_HIP = 8
    LEFT_KNEE = 9
    RIGHT_KNEE = 10
    LEFT_FOOT = 11
    RIGHT_FOOT = 12
    
    for w in range(num_windows):
        window_features = []
        
        for f in range(window_size):
            # Get frame data and reshape to (13 joints, 3 coordinates)
            frame_data = X_windows[w, f].reshape(13, 3)
            
            # Original features
            original_features = X_windows[w, f].flatten()
            
            # New engineered features
            new_features = []
            
            # Reference distances for normalization
            shoulder_distance = np.linalg.norm(
                frame_data[LEFT_SHOULDER] - frame_data[RIGHT_SHOULDER]
            )
            
            hip_distance = np.linalg.norm(
                frame_data[LEFT_HIP] - frame_data[RIGHT_HIP]
            )
            
            # 1. Lower body distances (normalized) - given higher importance for squat detection
            # Hip to knee distances
            left_hip_to_knee = np.linalg.norm(
                frame_data[LEFT_HIP] - frame_data[LEFT_KNEE]
            )
            right_hip_to_knee = np.linalg.norm(
                frame_data[RIGHT_HIP] - frame_data[RIGHT_KNEE]
            )
            new_features.append(left_hip_to_knee / (hip_distance + 1e-6))
            new_features.append(right_hip_to_knee / (hip_distance + 1e-6))
            
            # Knee to foot distances
            left_knee_to_foot = np.linalg.norm(
                frame_data[LEFT_KNEE] - frame_data[LEFT_FOOT]
            )
            right_knee_to_foot = np.linalg.norm(
                frame_data[RIGHT_KNEE] - frame_data[RIGHT_FOOT]
            )
            new_features.append(left_knee_to_foot / (hip_distance + 1e-6))
            new_features.append(right_knee_to_foot / (hip_distance + 1e-6))
            
            # Foot to hip distances - critical for squat detection
            left_foot_to_hip = np.linalg.norm(
                frame_data[LEFT_FOOT] - frame_data[LEFT_HIP]
            )
            right_foot_to_hip = np.linalg.norm(
                frame_data[RIGHT_FOOT] - frame_data[RIGHT_HIP]
            )
            new_features.append(left_foot_to_hip / (hip_distance + 1e-6))
            new_features.append(right_foot_to_hip / (hip_distance + 1e-6))
            
            # 2. Lower body angles (critical for squat detection)
            # Calculate knee angles
            left_upper_leg = frame_data[LEFT_KNEE] - frame_data[LEFT_HIP]
            right_upper_leg = frame_data[RIGHT_KNEE] - frame_data[RIGHT_HIP]
            left_lower_leg = frame_data[LEFT_FOOT] - frame_data[LEFT_KNEE]
            right_lower_leg = frame_data[RIGHT_FOOT] - frame_data[RIGHT_KNEE]
            
            # Left knee angle
            dot_product = np.dot(-left_upper_leg, left_lower_leg)
            left_upper_leg_mag = np.linalg.norm(left_upper_leg)
            left_lower_leg_mag = np.linalg.norm(left_lower_leg)
            cos_angle = dot_product / (left_upper_leg_mag * left_lower_leg_mag + 1e-6)
            angle_left_knee = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            new_features.append(angle_left_knee)
            
            # Right knee angle
            dot_product = np.dot(-right_upper_leg, right_lower_leg)
            right_upper_leg_mag = np.linalg.norm(right_upper_leg)
            right_lower_leg_mag = np.linalg.norm(right_lower_leg)
            cos_angle = dot_product / (right_upper_leg_mag * right_lower_leg_mag + 1e-6)
            angle_right_knee = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            new_features.append(angle_right_knee)
            
            # 3. Vertical position features (for squat depth)
            # Normalize hip height relative to overall body height
            hip_y = (frame_data[LEFT_HIP][1] + frame_data[RIGHT_HIP][1]) / 2
            shoulder_y = (frame_data[LEFT_SHOULDER][1] + frame_data[RIGHT_SHOULDER][1]) / 2
            foot_y = (frame_data[LEFT_FOOT][1] + frame_data[RIGHT_FOOT][1]) / 2
            body_height = abs(shoulder_y - foot_y)
            hip_height = hip_y / (body_height + 1e-6)
            new_features.append(hip_height)
            
            # 4. Include original upper body features with reduced weight (0.5)
            # Hand to hand distance
            hand_distance = np.linalg.norm(
                frame_data[LEFT_HAND] - frame_data[RIGHT_HAND]
            )
            new_features.append(0.5 * hand_distance / (shoulder_distance + 1e-6))
            
            # Hand to shoulder distances
            left_hand_to_shoulder = np.linalg.norm(
                frame_data[LEFT_HAND] - frame_data[LEFT_SHOULDER]
            )
            right_hand_to_shoulder = np.linalg.norm(
                frame_data[RIGHT_HAND] - frame_data[RIGHT_SHOULDER]
            )
            new_features.append(0.5 * left_hand_to_shoulder / (shoulder_distance + 1e-6))
            new_features.append(0.5 * right_hand_to_shoulder / (shoulder_distance + 1e-6))
            
            # Angle between upper arms
            left_upper_arm = frame_data[LEFT_ELBOW] - frame_data[LEFT_SHOULDER]
            right_upper_arm = frame_data[RIGHT_ELBOW] - frame_data[RIGHT_SHOULDER]
            
            dot_product = np.dot(left_upper_arm, right_upper_arm)
            left_arm_mag = np.linalg.norm(left_upper_arm)
            right_arm_mag = np.linalg.norm(right_upper_arm)
            cos_angle = dot_product / (left_arm_mag * right_arm_mag + 1e-6)
            angle_upper_arms = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            new_features.append(0.5 * angle_upper_arms)
            
            # Angle between forearms
            left_forearm = frame_data[LEFT_HAND] - frame_data[LEFT_ELBOW]
            right_forearm = frame_data[RIGHT_HAND] - frame_data[RIGHT_ELBOW]
            
            dot_product = np.dot(left_forearm, right_forearm)
            left_forearm_mag = np.linalg.norm(left_forearm)
            right_forearm_mag = np.linalg.norm(right_forearm)
            cos_angle = dot_product / (left_forearm_mag * right_forearm_mag + 1e-6)
            angle_forearms = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            new_features.append(0.5 * angle_forearms)
            
            # Elbow angles
            left_upper_arm_rev = frame_data[LEFT_SHOULDER] - frame_data[LEFT_ELBOW]
            left_forearm = frame_data[LEFT_HAND] - frame_data[LEFT_ELBOW]
            
            dot_product = np.dot(left_upper_arm_rev, left_forearm)
            left_upper_arm_rev_mag = np.linalg.norm(left_upper_arm_rev)
            left_forearm_mag = np.linalg.norm(left_forearm)
            cos_angle = dot_product / (left_upper_arm_rev_mag * left_forearm_mag + 1e-6)
            angle_left_elbow = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            new_features.append(0.5 * angle_left_elbow)
            
            right_upper_arm_rev = frame_data[RIGHT_SHOULDER] - frame_data[RIGHT_ELBOW]
            right_forearm = frame_data[RIGHT_HAND] - frame_data[RIGHT_ELBOW]
            
            dot_product = np.dot(right_upper_arm_rev, right_forearm)
            right_upper_arm_rev_mag = np.linalg.norm(right_upper_arm_rev)
            right_forearm_mag = np.linalg.norm(right_forearm)
            cos_angle = dot_product / (right_upper_arm_rev_mag * right_forearm_mag + 1e-6)
            angle_right_elbow = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            new_features.append(0.5 * angle_right_elbow)
            
            # Combine original and new features
            frame_engineered = np.concatenate([original_features, np.array(new_features)])
            window_features.append(frame_engineered)
        
        X_engineered.append(window_features)
    
    return np.array(X_engineered)


def augment_data(X, y_class, y_proximity, video_frames):
    """Apply focused data augmentation for 3D data with controlled growth"""
    # Find indices of start and stop frames (class 1 and 2)
    special_indices = np.where((y_class == 1) | (y_class == 2))[0]
    
    # Find indices of frames with high proximity (near start/stop)
    high_proximity_indices = np.where((y_proximity >= 0.7) & (y_class == 0))[0]
    
    # Combine special and high proximity indices
    indices_to_augment = np.concatenate([special_indices, high_proximity_indices])
    
    X_to_augment = X[indices_to_augment]
    y_class_to_augment = y_class[indices_to_augment]
    y_proximity_to_augment = y_proximity[indices_to_augment]
    video_frames_to_augment = [video_frames[i] for i in indices_to_augment]
    
    # Initialize augmented data with original data
    X_augmented = [X]
    y_class_augmented = [y_class]
    y_proximity_augmented = [y_proximity]
    video_frames_augmented = [video_frames]
    
    window_size = X.shape[1]
    
    # Define joint indices
    HEAD = 0
    LEFT_SHOULDER = 1
    LEFT_ELBOW = 2
    RIGHT_SHOULDER = 3
    RIGHT_ELBOW = 4
    LEFT_HAND = 5
    RIGHT_HAND = 6
    LEFT_HIP = 7
    RIGHT_HIP = 8
    LEFT_KNEE = 9
    RIGHT_KNEE = 10
    LEFT_FOOT = 11
    RIGHT_FOOT = 12
    
    # 1. Mirror on y-axis (flip x-coordinates)
    X_mirrored = X_to_augment.copy()
    
    # X coordinates are at indices 0, 3, 6, ... (every 3rd position)
    for i in range(X_mirrored.shape[0]):
        for j in range(window_size):
            # Mirror the original joint coordinates
            for k in range(0, 39, 3):
                X_mirrored[i, j, k] = -X_mirrored[i, j, k]
    
    X_augmented.append(X_mirrored)
    y_class_augmented.append(y_class_to_augment)
    y_proximity_augmented.append(y_proximity_to_augment)
    video_frames_augmented.append(video_frames_to_augment)
    
    # 2. Small scaling - just use one scale to avoid explosion
    X_scaled = X_to_augment.copy()
    scale = 0.95
    
    for i in range(X_scaled.shape[0]):
        for j in range(window_size):
            # Scale the original joint coordinates
            X_scaled[i, j, :39] = X_scaled[i, j, :39] * scale
    
    X_augmented.append(X_scaled)
    y_class_augmented.append(y_class_to_augment)
    y_proximity_augmented.append(y_proximity_to_augment)
    video_frames_augmented.append(video_frames_to_augment)
    
    # 3. NEW: Add squat depth variation - adjusting knee positions
    # Define lower body y-coordinate indices (using 3D format)
    knee_y_indices = [3*LEFT_KNEE + 1, 3*RIGHT_KNEE + 1]  # Y is at index 1 in 3D
    
    X_knee_shifted = X_to_augment.copy()
    for i in range(X_knee_shifted.shape[0]):
        for j in range(window_size):
            # Slightly adjust knee positions to create variation in squat depth
            for idx in knee_y_indices:
                X_knee_shifted[i, j, idx] = X_knee_shifted[i, j, idx] * 1.03
    
    X_augmented.append(X_knee_shifted)
    y_class_augmented.append(y_class_to_augment)
    y_proximity_augmented.append(y_proximity_to_augment)
    video_frames_augmented.append(video_frames_to_augment)
    
    # Combine all augmented data
    X_result = np.vstack(X_augmented)
    y_class_result = np.concatenate(y_class_augmented)
    y_proximity_result = np.concatenate(y_proximity_augmented)
    video_frames_result = sum(video_frames_augmented, [])
    
    return X_result, y_class_result, y_proximity_result, video_frames_result


# Create class weights to handle imbalance
def get_class_weights(y):
    """Calculate class weights to handle class imbalance"""
    class_counts = np.bincount(y)
    total = len(y)
    class_weights = {i: total / (len(class_counts) * count) for i, count in enumerate(class_counts)}
    return class_weights


# F1 score metric for training monitoring
def f1_metric(y_true, y_pred):
    precision = K.sum(y_true * y_pred) / (K.sum(y_pred) + K.epsilon())
    recall = K.sum(y_true * y_pred) / (K.sum(y_true) + K.epsilon())
    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return f1


# Dense model
def create_dense_model(input_shape):
    """Create a dense neural network model with dual outputs"""
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # Flatten the input
    x = layers.TimeDistributed(layers.Dense(64))(inputs)
    x = layers.Flatten()(x)
    
    # Hidden layers
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(64, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    # Classification output
    class_output = layers.Dense(3, activation='softmax', name='class_output')(x)
    
    # Proximity score output
    proximity_output = layers.Dense(1, activation='sigmoid', name='proximity_output')(x)
    
    # Create model with two outputs
    model = keras.Model(inputs=inputs, outputs=[class_output, proximity_output])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss={
            'class_output': 'sparse_categorical_crossentropy',
            'proximity_output': 'mse'
        },
        loss_weights={
            'class_output': 0.7,
            'proximity_output': 0.3
        },
        metrics={
            'class_output': ['accuracy', tf.keras.metrics.Precision(name='precision'), 
                           tf.keras.metrics.Recall(name='recall')],
            'proximity_output': ['mae']
        }
    )
    
    return model


# Main pipeline for training and evaluation
def run_complete_pipeline():
    """
    Complete pipeline for kinect squat detection:
    1. Initial training with default parameters
    2. Hyperparameter tuning with 10-fold CV
    3. Final training of best model on 80% data and evaluation on 20%
    """
    # Create directory for results
    os.makedirs("results", exist_ok=True)
    
    # Load data
    print("Loading data...")
    uncut_folder = './data/uncut'
    manual_labels_file = './data/start_stop_frames.csv'
    
    X_windows, y_class, y_proximity, video_frames = load_data_from_manual_labels(
        uncut_folder, manual_labels_file, window_size=5
    )
    
    # Add engineered features
    print("Engineering features...")
    X_engineered = add_engineered_features(X_windows)
    
    print(f"Data loaded: {X_engineered.shape} windows")
    print(f"Class distribution: {np.bincount(y_class)}")
    
    # Split data into training and testing sets (80% - 20%)
    # Stratify by class to maintain class distribution
    X_train, X_test, y_class_train, y_class_test, y_prox_train, y_prox_test, idx_train, idx_test = train_test_split(
        X_engineered, y_class, y_proximity, np.arange(len(X_engineered)),
        test_size=0.2, random_state=42, stratify=y_class
    )
    
    # Get video frames for train and test
    video_frames_train = [video_frames[i] for i in idx_train]
    video_frames_test = [video_frames[i] for i in idx_test]
    
    # Scale features
    scaler = StandardScaler()
    
    # Save original shapes
    train_shape = X_train.shape
    test_shape = X_test.shape
    
    # Reshape to 2D for scaling
    X_train_reshaped = X_train.reshape(-1, X_train.shape[2])
    X_test_reshaped = X_test.reshape(-1, X_test.shape[2])
    
    # Scale the data
    X_train_scaled = scaler.fit_transform(X_train_reshaped)
    X_test_scaled = scaler.transform(X_test_reshaped)
    
    # Reshape back to 3D
    X_train_scaled = X_train_scaled.reshape(train_shape)
    X_test_scaled = X_test_scaled.reshape(test_shape)
    
    # Save scaler for future use
    joblib.dump(scaler, 'results/feature_scaler.pkl')
    
    # Augment training data
    X_train_aug, y_class_train_aug, y_prox_train_aug, vf_train_aug = augment_data(
        X_train_scaled, y_class_train, y_prox_train, video_frames_train
    )
    
    print(f"Augmented training data: {X_train_aug.shape}")
    print(f"Class distribution in augmented training: {np.bincount(y_class_train_aug)}")
    
    # Calculate class weights
    class_weights = get_class_weights(y_class_train_aug)
    print("Class weights:", class_weights)
    
    # Part 1: Initial training with default parameters
    print("\n===== Part 1: Initial Training with Default Parameters =====")
    
    # Create timestamp for model saving
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # Create models
    input_shape = (X_train_aug.shape[1], X_train_aug.shape[2])
    dense_model = create_dense_model(input_shape)
    lstm_model = create_lstm_model(input_shape)
    
    # Train Dense model
    print("Training Dense model...")
    dense_history = dense_model.fit(
        X_train_aug, 
        {'class_output': y_class_train_aug, 'proximity_output': y_prox_train_aug},
        epochs=50,
        validation_split=0.2,
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint(f'results/dense_model_{timestamp}.h5', save_best_only=True, monitor='val_loss')
        ],
        class_weight={'class_output': class_weights},
        verbose=1
    )
    
    # Train LSTM model
    print("\nTraining LSTM model...")
    lstm_history = lstm_model.fit(
        X_train_aug, 
        {'class_output': y_class_train_aug, 'proximity_output': y_prox_train_aug},
        epochs=50,
        validation_split=0.2,
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint(f'results/lstm_model_{timestamp}.h5', save_best_only=True, monitor='val_loss')
        ],
        class_weight={'class_output': class_weights},
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating Dense model on test set...")
    dense_test_results = dense_model.evaluate(
        X_test_scaled, 
        {'class_output': y_class_test, 'proximity_output': y_prox_test},
        verbose=1
    )
    
    print("\nEvaluating LSTM model on test set...")
    lstm_test_results = lstm_model.evaluate(
        X_test_scaled, 
        {'class_output': y_class_test, 'proximity_output': y_prox_test},
        verbose=1
    )
    
    # Get predictions for visualization
    dense_predictions = dense_model.predict(X_test_scaled)
    dense_pred_classes = np.argmax(dense_predictions[0], axis=1)
    
    lstm_predictions = lstm_model.predict(X_test_scaled)
    lstm_pred_classes = np.argmax(lstm_predictions[0], axis=1)
    
    # Visualize confusion matrices
    print("\nDense model confusion matrix:")
    visualize_confusion_matrix(y_class_test, dense_pred_classes, "Dense Model (Initial)")
    
    print("\nLSTM model confusion matrix:")
    visualize_confusion_matrix(y_class_test, lstm_pred_classes, "LSTM Model (Initial)")
    
    # Evaluate practical usefulness
    dense_usefulness = evaluate_practical_usefulness(
        y_class_test, dense_pred_classes, video_frames_test, "Dense Model (Initial)"
    )
    
    lstm_usefulness = evaluate_practical_usefulness(
        y_class_test, lstm_pred_classes, video_frames_test, "LSTM Model (Initial)"
    )
    
    # Save initial results
    initial_results = {
        'dense': {
            'test_results': dense_test_results,
            'usefulness': dense_usefulness,
            'confusion_matrix': confusion_matrix(y_class_test, dense_pred_classes)
        },
        'lstm': {
            'test_results': lstm_test_results,
            'usefulness': lstm_usefulness,
            'confusion_matrix': confusion_matrix(y_class_test, lstm_pred_classes)
        }
    }
    
    # Save results
    import pickle
    with open(f'results/initial_results_{timestamp}.pkl', 'wb') as f:
        pickle.dump(initial_results, f)
    
    # Part 2: Hyperparameter Tuning with 10-fold CV
    print("\n===== Part 2: Hyperparameter Tuning with 10-fold CV =====")
    
    # Initialize stratified K-fold cross-validator
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    # Set up hyperparameter tuning with Keras Tuner
    tuner_configs = {
        'dense': {
            'name': 'Dense',
            'hypermodel': build_dense_hypermodel,
            'objective': 'val_class_output_f1',  # Focus on F1 score
            'max_trials': 20,  # Adjust based on available time
            'directory': 'results/tuners',
            'project_name': 'dense_tuner'
        },
        'lstm': {
            'name': 'LSTM',
            'hypermodel': build_lstm_hypermodel,
            'objective': 'val_class_output_f1',  # Focus on F1 score
            'max_trials': 20,  # Adjust based on available time
            'directory': 'results/tuners',
            'project_name': 'lstm_tuner'
        }
    }
    
    # Dictionary to track best hyperparameters and scores
    cv_results = {
        'dense': {
            'best_params': None,
            'best_score': -float('inf'),
            'fold_scores': [],
            'fold_params': []
        },
        'lstm': {
            'best_params': None,
            'best_score': -float('inf'),
            'fold_scores': [],
            'fold_params': []
        }
    }
    
    # Create timestamp for this CV run
    cv_timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # Run 10-fold CV for each model type
    for model_type, config in tuner_configs.items():
        print(f"\nStarting 10-fold CV for {config['name']} model...")
        
        fold = 1
        for train_idx, val_idx in skf.split(X_train_aug, y_class_train_aug):
            print(f"\nFold {fold}/10 for {config['name']} model")
            
            # Split data for this fold
            X_train_fold = X_train_aug[train_idx]
            X_val_fold = X_train_aug[val_idx]
            y_class_train_fold = y_class_train_aug[train_idx]
            y_class_val_fold = y_class_train_aug[val_idx]
            y_prox_train_fold = y_prox_train_aug[train_idx]
            y_prox_val_fold = y_prox_train_aug[val_idx]
            
            # Create tuner for this fold
            fold_tuner = Hyperband(
                hypermodel=config['hypermodel'],
                objective=config['objective'],
                max_epochs=30,
                factor=3,
                directory=f"{config['directory']}/fold_{fold}",
                project_name=f"{config['project_name']}_{cv_timestamp}",
                overwrite=True
            )
            
            # Create tensorboard callback
            log_dir = f"results/logs/{model_type}/fold_{fold}_{cv_timestamp}"
            tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
            
            # Search for best hyperparameters
            fold_tuner.search(
                x=X_train_fold,
                y={'class_output': y_class_train_fold, 'proximity_output': y_prox_train_fold},
                validation_data=(
                    X_val_fold, 
                    {'class_output': y_class_val_fold, 'proximity_output': y_prox_val_fold}
                ),
                epochs=30,
                callbacks=[
                    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
                    tensorboard_callback
                ],
                class_weight={'class_output': class_weights},
                verbose=1
            )
            
            # Get best hyperparameters for this fold
            best_hp = fold_tuner.get_best_hyperparameters(1)[0]
            best_params = best_hp.values
            
            # Build model with best hyperparameters
            best_model = fold_tuner.hypermodel.build(best_hp)
            
            # Train best model on this fold
            best_model.fit(
                X_train_fold,
                {'class_output': y_class_train_fold, 'proximity_output': y_prox_train_fold},
                epochs=30,
                validation_data=(
                    X_val_fold, 
                    {'class_output': y_class_val_fold, 'proximity_output': y_prox_val_fold}
                ),
                class_weight={'class_output': class_weights},
                callbacks=[
                    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
                ],
                verbose=1
            )
            
            # Evaluate on validation set
            eval_results = best_model.evaluate(
                X_val_fold,
                {'class_output': y_class_val_fold, 'proximity_output': y_prox_val_fold},
                verbose=0
            )
            
            # Get predictions for F1 score calculation
            predictions = best_model.predict(X_val_fold)
            pred_classes = np.argmax(predictions[0], axis=1)
            
            # Calculate F1 score
            from sklearn.metrics import f1_score
            f1 = f1_score(y_class_val_fold, pred_classes, average='macro')
            
            # Store results
            cv_results[model_type]['fold_scores'].append(f1)
            cv_results[model_type]['fold_params'].append(best_params)
            
            # Check if this is the best fold so far
            if f1 > cv_results[model_type]['best_score']:
                cv_results[model_type]['best_score'] = f1
                cv_results[model_type]['best_params'] = best_params
                
                # Save this model
                best_model.save(f'results/best_{model_type}_fold_{fold}_{cv_timestamp}.h5')
            
            print(f"Fold {fold} - F1 Score: {f1:.4f}")
            fold += 1
        
        # Calculate average F1 score across folds
        avg_f1 = np.mean(cv_results[model_type]['fold_scores'])
        std_f1 = np.std(cv_results[model_type]['fold_scores'])
        
        print(f"\n{config['name']} model 10-fold CV results:")
        print(f"Average F1 score: {avg_f1:.4f} ± {std_f1:.4f}")
        print(f"Best F1 score: {cv_results[model_type]['best_score']:.4f}")
        print("Best hyperparameters:")
        for param, value in cv_results[model_type]['best_params'].items():
            print(f"  {param}: {value}")
    
    # Save CV results
    with open(f'results/cv_results_{cv_timestamp}.pkl', 'wb') as f:
        pickle.dump(cv_results, f)
    
    # Determine overall best model type
    if cv_results['dense']['best_score'] > cv_results['lstm']['best_score']:
        best_model_type = 'dense'
    else:
        best_model_type = 'lstm'
    
    print(f"\nOverall best model type: {best_model_type}")
    print(f"Best F1 score: {cv_results[best_model_type]['best_score']:.4f}")
    
    # Part 3: Final training of best model on 80% data
    print("\n===== Part 3: Final Training of Best Model =====")
    
    # Get best hyperparameters
    best_params = cv_results[best_model_type]['best_params']
    
    # Create final model with best hyperparameters
    if best_model_type == 'dense':
        # Extract relevant hyperparameters for Dense model
        final_input_shape = (X_train_aug.shape[1], X_train_aug.shape[2])
        
        final_model = keras.Sequential()
        
        # Add TimeDistributed layer
        final_model.add(keras.Input(shape=final_input_shape))
        final_model.add(layers.TimeDistributed(layers.Dense(
            units=best_params.get('td_units', 64),
            activation=best_params.get('td_activation', 'relu')
        )))
        
        # Flatten
        final_model.add(layers.Flatten())
        
        # Add Dense layers
        num_dense_layers = best_params.get('num_dense_layers', 2)
        for i in range(num_dense_layers):
            final_model.add(layers.Dense(
                units=best_params.get(f'dense_{i}_units', 64),
                activation=best_params.get(f'dense_{i}_activation', 'relu'),
                kernel_initializer=best_params.get(f'dense_{i}_initializer', 'glorot_uniform'),
                kernel_regularizer=keras.regularizers.l2(best_params.get(f'dense_{i}_l2', 1e-4))
            ))
            
            # Batch normalization (optional)
            if best_params.get(f'batch_norm_{i}', False):
                final_model.add(layers.BatchNormalization())
            
            # Dropout
            final_model.add(layers.Dropout(best_params.get(f'dropout_{i}', 0.3)))
        
        # Add output layers
        class_output = layers.Dense(3, activation='softmax', name='class_output')(final_model.output)
        proximity_output = layers.Dense(1, activation='sigmoid', name='proximity_output')(final_model.output)
        
        # Create final model with two outputs
        final_model = keras.Model(inputs=final_model.input, outputs=[class_output, proximity_output])
    
    else:  # LSTM model
        # Extract relevant hyperparameters for LSTM model
        final_input_shape = (X_train_aug.shape[1], X_train_aug.shape[2])
        
        # Input layer
        inputs = keras.Input(shape=final_input_shape)
        
        # First LSTM layer
        x = layers.LSTM(
            units=best_params.get('lstm_1_units', 128),
            return_sequences=True,
            recurrent_dropout=best_params.get('lstm_1_rec_dropout', 0.0),
            kernel_regularizer=keras.regularizers.l2(best_params.get('lstm_1_l2', 1e-4))
        )(inputs)
        
        # Dropout
        x = layers.Dropout(best_params.get('dropout_1', 0.3))(x)
        
        # Second LSTM layer (optional)
        if best_params.get('use_second_lstm', True):
            x = layers.LSTM(
                units=best_params.get('lstm_2_units', 64),
                return_sequences=best_params.get('lstm_2_return_seq', False),
                recurrent_dropout=best_params.get('lstm_2_rec_dropout', 0.0),
                kernel_regularizer=keras.regularizers.l2(best_params.get('lstm_2_l2', 1e-4))
            )(x)
            x = layers.Dropout(best_params.get('dropout_2', 0.3))(x)
        else:
            # No second LSTM
            x = layers.LSTM(
                units=best_params.get('lstm_final_units', 64),
                return_sequences=False
            )(x)
        
        # Optional Dense layer
        if best_params.get('use_dense_layer', True):
            x = layers.Dense(
                units=best_params.get('dense_units', 32),
                activation=best_params.get('dense_activation', 'relu'),
                kernel_regularizer=keras.regularizers.l2(best_params.get('dense_l2', 1e-4))
            )(x)
            
            # Optional batch normalization
            if best_params.get('use_batch_norm', False):
                x = layers.BatchNormalization()(x)
                
            x = layers.Dropout(best_params.get('dropout_final', 0.3))(x)
        
        # Output layers
        class_output = layers.Dense(3, activation='softmax', name='class_output')(x)
        proximity_output = layers.Dense(1, activation='sigmoid', name='proximity_output')(x)
        
        # Create final model
        final_model = keras.Model(inputs=inputs, outputs=[class_output, proximity_output])
    
    # Compile final model
    learning_rate = best_params.get('learning_rate', 0.001)
    class_loss_weight = best_params.get('class_loss_weight', 0.7)
    proximity_loss_weight = 1.0 - class_loss_weight
    
    final_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            'class_output': 'sparse_categorical_crossentropy',
            'proximity_output': 'mse'
        },
        loss_weights={
            'class_output': class_loss_weight,
            'proximity_output': proximity_loss_weight
        },
        metrics={
            'class_output': ['accuracy', tf.keras.metrics.Precision(name='precision'), 
                           tf.keras.metrics.Recall(name='recall')],
            'proximity_output': ['mae']
        }
    )
    
    # Print final model summary
    print(f"\nFinal model architecture ({best_model_type} type):")
    final_model.summary()
    
    # Train final model
    print("\nTraining final model on all training data...")
    
    # Create timestamp for final model
    final_timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    final_history = final_model.fit(
        X_train_aug, 
        {'class_output': y_class_train_aug, 'proximity_output': y_prox_train_aug},
        epochs=100,  # Train longer for final model
        validation_split=0.1,  # Small validation to monitor training
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ModelCheckpoint(f'results/final_{best_model_type}_model_{final_timestamp}.h5', 
                          save_best_only=True, monitor='val_loss'),
            TensorBoard(log_dir=f"results/logs/final_{best_model_type}_{final_timestamp}")
        ],
        class_weight={'class_output': class_weights},
        verbose=1
    )
    
    # Plot training history
    plt.figure(figsize=(15, 10))
    
    # Plot loss
    plt.subplot(2, 2, 1)
    plt.plot(final_history.history['loss'], label='Training Loss')
    plt.plot(final_history.history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(2, 2, 2)
    plt.plot(final_history.history['class_output_accuracy'], label='Training Accuracy')
    plt.plot(final_history.history['val_class_output_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot precision
    plt.subplot(2, 2, 3)
    plt.plot(final_history.history['class_output_precision'], label='Training Precision')
    plt.plot(final_history.history['val_class_output_precision'], label='Validation Precision')
    plt.title('Precision')
    plt.xlabel('Epoch')
    plt.ylabel('Precision')
    plt.legend()
    
    # Plot recall
    plt.subplot(2, 2, 4)
    plt.plot(final_history.history['class_output_recall'], label='Training Recall')
    plt.plot(final_history.history['val_class_output_recall'], label='Validation Recall')
    plt.title('Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'results/final_model_training_history_{final_timestamp}.png')
    plt.show()
    
    # Save final model and scaler
    final_model.save(f'results/final_{best_model_type}_model.h5')
    joblib.dump(scaler, 'results/final_scaler.pkl')
    
    # Save best hyperparameters
    with open('results/best_hyperparameters.json', 'w') as f:
        import json
        json.dump(best_params, f, indent=4)
    
    # Save best model type
    with open('results/best_model_type.txt', 'w') as f:
        f.write(best_model_type)
    
    # Final evaluation on test set
    print("\nFinal evaluation on test set...")
    final_test_results = final_model.evaluate(
        X_test_scaled, 
        {'class_output': y_class_test, 'proximity_output': y_prox_test},
        verbose=1
    )
    
    # Get predictions
    final_predictions = final_model.predict(X_test_scaled)
    final_pred_classes = np.argmax(final_predictions[0], axis=1)
    
    # Visualize confusion matrix
    print("\nFinal model confusion matrix:")
    visualize_confusion_matrix(y_class_test, final_pred_classes, f"Final {best_model_type.capitalize()} Model")
    
    # Evaluate practical usefulness
    final_usefulness = evaluate_practical_usefulness(
        y_class_test, final_pred_classes, video_frames_test, f"Final {best_model_type.capitalize()} Model"
    )
    
    # Save final test results
    final_results = {
        'model_type': best_model_type,
        'hyperparameters': best_params,
        'test_results': final_test_results,
        'usefulness': final_usefulness,
        'confusion_matrix': confusion_matrix(y_class_test, final_pred_classes),
        'test_predictions': final_pred_classes,
        'test_true_labels': y_class_test
    }
    
    with open(f'results/final_test_results_{final_timestamp}.pkl', 'wb') as f:
        pickle.dump(final_results, f)
    
    # Print final results
    print("\n===== Final Results =====")
    _, total_loss, class_loss, prox_loss, acc, prec, recall, prox_mae = final_test_results
    
    # Calculate F1 score
    f1 = 2 * ((prec * recall) / (prec + recall + 1e-6))
    
    print(f"Model Type: {best_model_type.capitalize()}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Proximity MAE: {prox_mae:.4f}")
    
    print("\nPractical Usefulness Metrics:")
    print(f"Average distance from ground truth start frames: {final_usefulness['avg_start_error']:.2f} frames")
    print(f"Average distance from ground truth stop frames: {final_usefulness['avg_stop_error']:.2f} frames")
    print(f"Missed starts: {final_usefulness['missed_starts']}")
    print(f"Missed stops: {final_usefulness['missed_stops']}")
    print(f"False starts: {final_usefulness['false_starts']}")
    print(f"False stops: {final_usefulness['false_stops']}")
    
    print("\nComplete pipeline finished successfully!")
    return final_model, final_results


# Example function to detect start/stop positions in new data
def detect_start_stop_positions(model, scaler, uncut_file_path, window_size=5):
    """Apply the trained model to detect start and stop positions in a new uncut file"""
    # Load uncut data
    uncut_df = pd.read_csv(uncut_file_path)
    
    # Create sliding windows
    X_windows = []
    frame_numbers = []
    
    for i in range(len(uncut_df) - window_size + 1):
        window = uncut_df.iloc[i:i+window_size]
        
        # Extract features (exclude FrameNo)
        window_features = window.iloc[:, 1:].values.astype(float)
        X_windows.append(window_features)
        
        # Store frame number of center frame
        center_idx = i + window_size // 2
        frame_numbers.append(uncut_df.iloc[center_idx]['FrameNo'])
    
    X_windows = np.array(X_windows)
    
    # Add engineered features
    X_engineered = add_engineered_features(X_windows)
    
    # Scale using the same scaler used during training
    orig_shape = X_engineered.shape
    X_reshaped = X_engineered.reshape(-1, X_engineered.shape[2])
    X_scaled = scaler.transform(X_reshaped)
    X_scaled = X_scaled.reshape(orig_shape)
    
    # Get predictions
    predictions = model.predict(X_scaled)
    y_pred_classes = np.argmax(predictions[0], axis=1)
    y_pred_proximity = predictions[1].flatten()
    
    # Combine class prediction and proximity for more robust detection
    start_candidates = []
    stop_candidates = []
    
    for i, (frame, cls, prox) in enumerate(zip(frame_numbers, y_pred_classes, y_pred_proximity)):
        if cls == 1:  # Start frame
            start_candidates.append((frame, prox))
        elif cls == 2:  # Stop frame
            stop_candidates.append((frame, prox))
    
    # Choose start and stop frames with highest proximity scores
    detected_start = None
    detected_stop = None
    
    if start_candidates:
        start_candidates.sort(key=lambda x: x[1], reverse=True)
        detected_start = start_candidates[0][0]
    
    if stop_candidates:
        stop_candidates.sort(key=lambda x: x[1], reverse=True)
        detected_stop = stop_candidates[0][0]
    
    # If no start/stop detected, use proximity scores above a threshold
    if detected_start is None or detected_stop is None:
        high_prox_frames = [(frame, cls, prox) for frame, cls, prox in zip(frame_numbers, y_pred_classes, y_pred_proximity) if prox > 0.8]
        
        if high_prox_frames:
            high_prox_frames.sort(key=lambda x: x[0])  # Sort by frame number
            
            if detected_start is None and any(cls == 1 for _, cls, _ in high_prox_frames):
                start_frames = [frame for frame, cls, _ in high_prox_frames if cls == 1]
                detected_start = start_frames[0]
            
            if detected_stop is None and any(cls == 2 for _, cls, _ in high_prox_frames):
                stop_frames = [frame for frame, cls, _ in high_prox_frames if cls == 2]
                detected_stop = stop_frames[-1]
    
    return detected_start, detected_stop


# Main execution
if __name__ == "__main__":
    # Run the complete pipeline
    final_model, final_results = run_complete_pipeline()
    
    # Example of how to use the trained model on new data
    print("\nExample: How to use the best model on new data:")
    print("""
    # 1. Load the best model and scaler
    best_model = keras.models.load_model('results/final_dense_model.h5')
    best_scaler = joblib.load('results/final_scaler.pkl')

    # 2. Detect start/stop positions in a new file
    detected_start, detected_stop = detect_start_stop_positions(
        best_model, best_scaler, './data/uncut/new_exercise.csv'
    )
    print(f"Detected start frame: {detected_start}")
    print(f"Detected stop frame: {detected_stop}")
    """)



# Hypermodel definition for LSTM model
def build_lstm_hypermodel(hp):
    """Create a tunable LSTM model with dual outputs"""
    # Input shape is determined during the training process
    input_shape = (hp.Choice('window_size', [3, 5, 7]), 
                  hp.Int('feature_dim', min_value=39, max_value=60, step=21, default=39))
    
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # First LSTM layer with tunable units and dropout
    x = layers.LSTM(
        units=hp.Int('lstm_1_units', min_value=32, max_value=256, step=32),
        return_sequences=True,
        recurrent_dropout=hp.Float('lstm_1_rec_dropout', min_value=0.0, max_value=0.3, step=0.1),
        kernel_regularizer=keras.regularizers.l2(
            hp.Float('lstm_1_l2', min_value=1e-5, max_value=1e-3, sampling='log'))
    )(inputs)
    
    # Regular dropout after LSTM
    x = layers.Dropout(hp.Float('dropout_1', min_value=0.0, max_value=0.5, step=0.1))(x)
    
    # Second LSTM layer (optional)
    if hp.Boolean('use_second_lstm'):
        x = layers.LSTM(
            units=hp.Int('lstm_2_units', min_value=16, max_value=128, step=16),
            return_sequences=hp.Boolean('lstm_2_return_seq'),
            recurrent_dropout=hp.Float('lstm_2_rec_dropout', min_value=0.0, max_value=0.3, step=0.1),
            kernel_regularizer=keras.regularizers.l2(
                hp.Float('lstm_2_l2', min_value=1e-5, max_value=1e-3, sampling='log'))
        )(x)
        x = layers.Dropout(hp.Float('dropout_2', min_value=0.0, max_value=0.5, step=0.1))(x)
    else:
        # If no second LSTM, ensure we don't have return_sequences=True from first LSTM
        x = layers.LSTM(
            units=hp.Int('lstm_final_units', min_value=16, max_value=128, step=16),
            return_sequences=False
        )(x)
    
    # Optional Dense layer before output
    if hp.Boolean('use_dense_layer'):
        x = layers.Dense(
            units=hp.Int('dense_units', min_value=16, max_value=128, step=16),
            activation=hp.Choice('dense_activation', ['relu', 'elu', 'selu']),
            kernel_regularizer=keras.regularizers.l2(
                hp.Float('dense_l2', min_value=1e-5, max_value=1e-3, sampling='log'))
        )(x)
        
        # Optional batch normalization 
        if hp.Boolean('use_batch_norm'):
            x = layers.BatchNormalization()(x)
            
        x = layers.Dropout(hp.Float('dropout_final', min_value=0.0, max_value=0.5, step=0.1))(x)
    
    # Classification output
    class_output = layers.Dense(3, activation='softmax', name='class_output')(x)
    
    # Proximity score output
    proximity_output = layers.Dense(1, activation='sigmoid', name='proximity_output')(x)
    
    # Create model with two outputs
    model = keras.Model(inputs=inputs, outputs=[class_output, proximity_output])
    
    # Learning rate tuning
    learning_rate = hp.Float('learning_rate', min_value=1e-4, max_value=1e-2, sampling='log')
    
    # Class vs proximity loss weight balance
    class_weight = hp.Float('class_loss_weight', min_value=0.5, max_value=0.9, step=0.1)
    proximity_weight = 1.0 - class_weight
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            'class_output': 'sparse_categorical_crossentropy',
            'proximity_output': 'mse'
        },
        loss_weights={
            'class_output': class_weight,
            'proximity_output': proximity_weight
        },
        metrics={
            'class_output': ['accuracy', tf.keras.metrics.Precision(name='precision'), 
                         tf.keras.metrics.Recall(name='recall')],
            'proximity_output': ['mae']
        }
    )
    
    return model


# LSTM model
def create_lstm_model(input_shape):
    """Create an LSTM model with dual outputs"""
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # LSTM layers
    x = layers.LSTM(128, return_sequences=True)(inputs)
    x = layers.Dropout(0.3)(x)
    
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(32, activation='relu')(x)
    
    # Classification output
    class_output = layers.Dense(3, activation='softmax', name='class_output')(x)
    
    # Proximity score output
    proximity_output = layers.Dense(1, activation='sigmoid', name='proximity_output')(x)
    
    # Create model with two outputs
    model = keras.Model(inputs=inputs, outputs=[class_output, proximity_output])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss={
            'class_output': 'sparse_categorical_crossentropy',
            'proximity_output': 'mse'
        },
        loss_weights={
            'class_output': 0.7,
            'proximity_output': 0.3
        },
        metrics={
            'class_output': ['accuracy', tf.keras.metrics.Precision(name='precision'), 
                           tf.keras.metrics.Recall(name='recall')],
            'proximity_output': ['mae']
        }
    )
    
    return model


def visualize_confusion_matrix(y_true, y_pred, model_name):
    """Visualize confusion matrix for model evaluation"""
    # Compute confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Regular', 'Start', 'Stop'],
                yticklabels=['Regular', 'Start', 'Stop'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.show()
    
    # Classification report
    print(f"\nClassification Report - {model_name}:")
    print(classification_report(y_true, y_pred, 
                              target_names=['Regular', 'Start', 'Stop']))
    
    return conf_matrix


def evaluate_practical_usefulness(y_true, y_pred, video_frames, model_name):
    """Evaluate how useful the model is in a practical application"""
    # Group predictions by video
    video_predictions = {}
    for i, (video_id, frame_no) in enumerate(video_frames):
        if video_id not in video_predictions:
            video_predictions[video_id] = []
        
        video_predictions[video_id].append((frame_no, y_true[i], y_pred[i]))
    
    # Process each video
    start_errors = []
    stop_errors = []
    missed_starts = 0
    missed_stops = 0
    false_starts = 0
    false_stops = 0
    
    for video_id, predictions in video_predictions.items():
        # Sort by frame number
        predictions.sort(key=lambda x: x[0])
        
        # Find true start and stop frames
        true_start_entries = [(frame, pred) for frame, true_class, pred in predictions if true_class == 1]
        true_stop_entries = [(frame, pred) for frame, true_class, pred in predictions if true_class == 2]
        
        if true_start_entries:
            true_start_frame = true_start_entries[0][0]
            true_start_pred = true_start_entries[0][1]
            
            # Check if correctly predicted
            if true_start_pred == 1:
                start_errors.append(0)  # No error
            else:
                missed_starts += 1
                
                # Find closest predicted start
                pred_start_entries = [(frame, abs(frame - true_start_frame)) 
                                     for frame, _, pred in predictions if pred == 1]
                
                if pred_start_entries:
                    # Sort by distance
                    pred_start_entries.sort(key=lambda x: x[1])
                    start_errors.append(pred_start_entries[0][1])
                else:
                    start_errors.append(float('inf'))  # No prediction
        
        if true_stop_entries:
            true_stop_frame = true_stop_entries[0][0]
            true_stop_pred = true_stop_entries[0][1]
            
            # Check if correctly predicted
            if true_stop_pred == 2:
                stop_errors.append(0)  # No error
            else:
                missed_stops += 1
                
                # Find closest predicted stop
                pred_stop_entries = [(frame, abs(frame - true_stop_frame)) 
                                    for frame, _, pred in predictions if pred == 2]
                
                if pred_stop_entries:
                    # Sort by distance
                    pred_stop_entries.sort(key=lambda x: x[1])
                    stop_errors.append(pred_stop_entries[0][1])
                else:
                    stop_errors.append(float('inf'))  # No prediction
        
        # Count false positives
        for frame, true_class, pred in predictions:
            if pred == 1 and true_class != 1:
                false_starts += 1
            if pred == 2 and true_class != 2:
                false_stops += 1
    
    # Filter out infinities
    finite_start_errors = [e for e in start_errors if e != float('inf')]
    finite_stop_errors = [e for e in stop_errors if e != float('inf')]
    
    # Calculate average errors
    avg_start_error = np.mean(finite_start_errors) if finite_start_errors else float('inf')
    avg_stop_error = np.mean(finite_stop_errors) if finite_stop_errors else float('inf')
    
    print(f"\nPractical Usefulness - {model_name}:")
    print(f"Average distance from ground truth start frames: {avg_start_error:.2f} frames")
    print(f"Average distance from ground truth stop frames: {avg_stop_error:.2f} frames")
    print(f"Missed starts: {missed_starts}/{len(true_start_entries) if 'true_start_entries' in locals() else 0}")
    print(f"Missed stops: {missed_stops}/{len(true_stop_entries) if 'true_stop_entries' in locals() else 0}")
    print(f"False starts: {false_starts}")
    print(f"False stops: {false_stops}")
    
    # Create a histogram of the errors
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    if finite_start_errors:
        plt.hist(finite_start_errors, bins=10, color='blue', alpha=0.7)
        plt.axvline(avg_start_error, color='red', linestyle='dashed', linewidth=2)
    plt.title(f'Start Frame Errors - {model_name}')
    plt.xlabel('Absolute Error (frames)')
    plt.ylabel('Count')
    
    plt.subplot(1, 2, 2)
    if finite_stop_errors:
        plt.hist(finite_stop_errors, bins=10, color='green', alpha=0.7)
        plt.axvline(avg_stop_error, color='red', linestyle='dashed', linewidth=2)
    plt.title(f'Stop Frame Errors - {model_name}')
    plt.xlabel('Absolute Error (frames)')
    plt.ylabel('Count')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'avg_start_error': avg_start_error,
        'avg_stop_error': avg_stop_error,
        'missed_starts': missed_starts,
        'missed_stops': missed_stops,
        'false_starts': false_starts,
        'false_stops': false_stops
    }


# Hypermodel definition for Dense model
def build_dense_hypermodel(hp):
    """Create a tunable dense neural network model with dual outputs"""
    # Input shape is determined during the training process
    input_shape = (hp.Choice('window_size', [3, 5, 7]), 
                  hp.Int('feature_dim', min_value=39, max_value=60, step=21, default=39))
    
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # TimeDistributed layer with tunable units
    x = layers.TimeDistributed(layers.Dense(
        units=hp.Int('td_units', min_value=32, max_value=128, step=32),
        activation=hp.Choice('td_activation', ['relu', 'elu', 'selu'])
    ))(inputs)
    
    # Flatten the input
    x = layers.Flatten()(x)
    
    # Number of Dense layers (1-3)
    for i in range(hp.Int('num_dense_layers', 1, 3)):
        x = layers.Dense(
            units=hp.Int(f'dense_{i}_units', min_value=32, max_value=256, step=32),
            activation=hp.Choice(f'dense_{i}_activation', ['relu', 'elu', 'selu']),
            kernel_initializer=hp.Choice(f'dense_{i}_initializer', 
                                      ['glorot_uniform', 'he_normal', 'he_uniform']),
            kernel_regularizer=keras.regularizers.l2(
                hp.Float(f'dense_{i}_l2', min_value=1e-5, max_value=1e-2, sampling='log'))
        )(x)
        
        # Batch normalization (optional)
        if hp.Boolean(f'batch_norm_{i}'):
            x = layers.BatchNormalization()(x)
        
        # Dropout rate
        x = layers.Dropout(hp.Float(f'dropout_{i}', min_value=0.0, max_value=0.5, step=0.1))(x)
    
    # Classification output
    class_output = layers.Dense(3, activation='softmax', name='class_output')(x)
    
    # Proximity score output
    proximity_output = layers.Dense(1, activation='sigmoid', name='proximity_output')(x)
    
    # Create model with two outputs
    model = keras.Model(inputs=inputs, outputs=[class_output, proximity_output])
    
    # Learning rate tuning
    learning_rate = hp.Float('learning_rate', min_value=1e-4, max_value=1e-2, sampling='log')
    
    # Class vs proximity loss weight balance
    class_weight = hp.Float('class_loss_weight', min_value=0.5, max_value=0.9, step=0.1)
    proximity_weight = 1.0 - class_weight
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            'class_output': 'sparse_categorical_crossentropy',
            'proximity_output': 'mse'
        },
        loss_weights={
            'class_output': class_weight,
            'proximity_output': proximity_weight
        },
        metrics={
            'class_output': ['accuracy', tf.keras.metrics.Precision(name='precision'), 
                         tf.keras.metrics.Recall(name='recall')],
            'proximity_output': ['mae']
        }
    )
    
    return model