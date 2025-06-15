import logging
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.keras
from typing import Dict, List, Tuple
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


class ExerciseDetectionService:
    """Service responsible for detecting exercise intervals using ML models"""
    
    def __init__(
        self,
        exercise_model_path: str,
        exercise_scaler_path: str,
        threshold_path: str,
        window_size: int = 40,
        stride: int = 1,
        conf_threshold: float = 0.7,
        min_duration: int = 9,
        smooth_window: int = 11,
        smooth_poly_order: int = 2,
        mlflow_uri: str = "http://127.0.0.1:4800"
    ):
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(mlflow_uri)
        
        # Load models and scalers
        self.exercise_model = mlflow.keras.load_model(exercise_model_path)
        self.exercise_scaler = joblib.load(exercise_scaler_path)
        
        # Load optimal threshold
        try:
            self.optimal_threshold = joblib.load(threshold_path)
            logger.info(f"Using Youden's J optimal threshold: {self.optimal_threshold:.4f}")
        except (FileNotFoundError, IOError):
            self.optimal_threshold = 0.5
            logger.warning(f"Threshold file not found, using default: {self.optimal_threshold}")
        
        # Exercise detection parameters
        self.window_size = window_size
        self.stride = stride
        self.conf_threshold = conf_threshold
        self.min_duration = min_duration
        
        # Smoothing parameters
        self.smooth_window = smooth_window
        self.smooth_poly_order = smooth_poly_order
        
        logger.info(f"Initialized ExerciseDetectionService with parameters: " 
                   f"window_size={window_size}, stride={stride}, "
                   f"conf_threshold={conf_threshold}, min_duration={min_duration}, "
                   f"optimal_threshold={self.optimal_threshold:.4f}")
    
    def _smooth_predictions(self, scores: np.ndarray, window_length: int = None, 
                       polyorder: int = None) -> np.ndarray:
        """Apply Savitzky-Golay filter to smooth confidence scores"""
        
        # Input validation
        if len(scores) == 0:
            return scores
        
        # Handle 1D case
        scores_1d = np.asarray(scores).flatten()
        
        # Use class parameters as defaults
        if window_length is None:
            window_length = self.smooth_window
        if polyorder is None:
            polyorder = self.smooth_poly_order
        
        # Check if we have enough data points for smoothing
        if len(scores_1d) < 3:
            logger.debug("Too few data points for smoothing, returning original scores")
            return scores
        
        # Ensure window_length is odd and valid
        if window_length % 2 == 0:
            window_length += 1
        
        # Window length cannot be larger than the data length
        window_length = min(window_length, len(scores_1d))
        
        # Ensure minimum window length of 3
        if window_length < 3:
            window_length = 3
        elif window_length % 2 == 0:
            window_length -= 1
        
        # Polynomial order must be less than window length
        polyorder = min(polyorder, window_length - 1)
        
        try:
            # Apply Savitzky-Golay filter
            smoothed = savgol_filter(scores_1d, window_length, polyorder, mode='nearest')
            
            # Preserve original shape
            smoothed = smoothed.reshape(scores.shape)
            
            logger.debug(f"Applied Savitzky-Golay smoothing: window={window_length}, poly_order={polyorder}")
            return smoothed
            
        except Exception as e:
            # Fall back to original scores if smoothing fails
            logger.warning(f"Smoothing failed ({e}), returning original scores")
            return scores
    
    def _create_windows(self, feat_df: pd.DataFrame, window_size: int = None, 
                       stride: int = None) -> np.ndarray:
        """Create sliding windows from sequential data"""
        if window_size is None:
            window_size = self.window_size
        if stride is None:
            stride = self.stride
        
        X = feat_df.values
        n_samples, n_feats = X.shape
        n_windows = (n_samples - window_size) // stride + 1
        
        if n_windows <= 0:
            logger.warning(f"Not enough data for windowing: {n_samples} samples, window size {window_size}")
            return np.array([])
        
        Xw = np.zeros((n_windows, window_size, n_feats))
        for i in range(n_windows):
            idx = i * stride
            Xw[i] = X[idx:idx + window_size]
        
        return Xw
    
    def _detect_exercise_boundaries(self, preds: np.ndarray, confs: np.ndarray, 
                                   conf_threshold: float = None, 
                                   min_duration: int = None) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Detect start/end frames of exercise sequences with adaptive thresholds"""
        if conf_threshold is None:
            conf_threshold = self.conf_threshold
        if min_duration is None:
            min_duration = self.min_duration
        
        # Adaptive thresholds based on confidence distribution
        start_threshold = conf_threshold - 0.05
        end_threshold = conf_threshold + 0.05
        
        # Smooth confidence scores
        smoothed_confs = self._smooth_predictions(confs)
        
        binary_intervals = []
        in_ex = False
        start = 0
        
        # Binary transition pass with smoothed predictions
        for i in range(1, len(preds)):
            if not in_ex and preds[i-1] == 0 and preds[i] == 1:
                in_ex, start = True, i
            elif in_ex and preds[i-1] == 1 and preds[i] == 0:
                if i - start >= min_duration:
                    adjusted_start = max(0, start - 2)
                    adjusted_end = min(len(preds) - 1, i + 2)
                    binary_intervals.append((adjusted_start, adjusted_end))
                in_ex = False
        
        if in_ex and len(preds) - start >= min_duration:
            adjusted_start = max(0, start - 2)
            adjusted_end = len(preds) - 1
            binary_intervals.append((adjusted_start, adjusted_end))
        
        # Confidence threshold pass with adaptive thresholds
        conf_intervals = []
        in_ex = False
        for i, c in enumerate(smoothed_confs):
            if not in_ex and c >= start_threshold:
                in_ex, start = True, i
            elif in_ex and c < end_threshold:
                if i - start >= min_duration:
                    adjusted_start = max(0, start - 2)
                    adjusted_end = min(len(smoothed_confs) - 1, i + 2)
                    conf_intervals.append((adjusted_start, adjusted_end))
                in_ex = False
        
        if in_ex and len(smoothed_confs) - start >= min_duration:
            adjusted_start = max(0, start - 2)
            adjusted_end = len(smoothed_confs) - 1
            conf_intervals.append((adjusted_start, adjusted_end))
        
        # Merge close intervals
        if binary_intervals:
            merged = [binary_intervals[0]]
            for interval in binary_intervals[1:]:
                if interval[0] - merged[-1][1] <= min_duration // 2:
                    merged[-1] = (merged[-1][0], interval[1])
                else:
                    merged.append(interval)
            binary_intervals = merged
        
        if conf_intervals:
            merged = [conf_intervals[0]]
            for interval in conf_intervals[1:]:
                if interval[0] - merged[-1][1] <= min_duration // 2:
                    merged[-1] = (merged[-1][0], interval[1])
                else:
                    merged.append(interval)
            conf_intervals = merged
        
        return binary_intervals, conf_intervals
    
    def predict_exercise_intervals(self, df_feat: pd.DataFrame, frames: np.ndarray) -> Dict:
        """Predict exercise intervals from feature-engineered data"""
        # Check for NaN values
        if df_feat.isna().any().any():
            logger.warning("Found NaN values; filling with column means.")
            df_feat = df_feat.fillna(df_feat.mean())
        
        # Remove non-feature columns
        if 'FrameNo' in df_feat.columns:
            df_feat = df_feat.drop(['FrameNo'], axis=1)
        if 'video_id' in df_feat.columns:
            df_feat = df_feat.drop(['video_id'], axis=1)
        
        logger.info(f"Processing {len(df_feat)} frames for exercise detection")
        
        try:
            # Create sliding windows
            Xw = self._create_windows(df_feat, stride=self.stride)
            if len(Xw) == 0:
                return {
                    'binary_intervals': [],
                    'confidence_intervals': [],
                    'frame_predictions': np.zeros(len(df_feat)),
                    'frame_confidences': np.zeros(len(df_feat)),
                    'original_frames': frames
                }
            
            # Apply scaler
            n_w, _, n_f = Xw.shape
            X2d = Xw.reshape(n_w, self.window_size * n_f)
            X2d = self.exercise_scaler.transform(X2d)
            Xw = X2d.reshape(n_w, self.window_size, n_f)
            
            # Predict
            y_prob = self.exercise_model.predict(Xw, verbose=0).flatten()
            logger.info(f"Prediction statistics - Min: {np.min(y_prob):.4f}, Max: {np.max(y_prob):.4f}, "
                       f"Mean: {np.mean(y_prob):.4f}, Values > {self.optimal_threshold:.2f}: "
                       f"{np.sum(y_prob > self.optimal_threshold)}/{len(y_prob)}")
            
            # Use calibrated optimal threshold
            y_pred = (y_prob > self.optimal_threshold).astype(int)
            
            # Re-aggregate to per-frame votes & confidences
            frame_counts = np.zeros(len(df_feat))
            frame_votes = np.zeros(len(df_feat))
            frame_conf_sum = np.zeros(len(df_feat))
            
            for win_idx in range(n_w):
                start = win_idx * self.stride
                for j in range(self.window_size):
                    if start + j < len(frame_counts):
                        frame_votes[start + j] += y_pred[win_idx]
                        frame_conf_sum[start + j] += y_prob[win_idx]
                        frame_counts[start + j] += 1
            
            valid = frame_counts > 0
            frame_conf = np.zeros_like(frame_conf_sum)
            frame_pred = np.zeros_like(frame_votes)
            frame_conf[valid] = frame_conf_sum[valid] / frame_counts[valid]
            
            # Apply optimal threshold to aggregated confidences
            frame_pred[valid] = (frame_conf[valid] >= self.optimal_threshold).astype(int)
            
            # Apply smoothing for final predictions
            frame_conf_smooth = self._smooth_predictions(frame_conf)
            
            # Detect intervals
            bin_ints, conf_ints = self._detect_exercise_boundaries(
                frame_pred, frame_conf_smooth,
                conf_threshold=self.conf_threshold,
                min_duration=self.min_duration
            )
            
            # Map back to original FrameNo labels
            def map_to_frameno(intervals):
                return [(int(frames[s]) if s < len(frames) else int(frames[-1]),
                        int(frames[e]) if e < len(frames) else int(frames[-1])) 
                       for s, e in intervals]
            
            return {
                'binary_intervals': map_to_frameno(bin_ints),
                'confidence_intervals': map_to_frameno(conf_ints),
                'frame_predictions': frame_pred,
                'frame_confidences': frame_conf_smooth,
                'original_frames': frames
            }
            
        except Exception as e:
            logger.error(f"Error in exercise detection: {str(e)}", exc_info=True)
            return {
                'binary_intervals': [],
                'confidence_intervals': [],
                'frame_predictions': np.zeros(len(df_feat)),
                'frame_confidences': np.zeros(len(df_feat)),
                'original_frames': frames
            }