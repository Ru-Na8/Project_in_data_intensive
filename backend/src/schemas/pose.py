from pydantic import BaseModel


class PoseDataCreate(BaseModel):
    FrameNo: int
    # Nose
    nose_x: float
    nose_y: float
    nose_score: float
    # Left eye
    left_eye_x: float
    left_eye_y: float
    left_eye_score: float
    # Right eye
    right_eye_x: float
    right_eye_y: float
    right_eye_score: float
    # Left ear
    left_ear_x: float
    left_ear_y: float
    left_ear_score: float
    # Right ear
    right_ear_x: float
    right_ear_y: float
    right_ear_score: float
    # Left shoulder
    left_shoulder_x: float
    left_shoulder_y: float
    left_shoulder_score: float
    # Right shoulder
    right_shoulder_x: float
    right_shoulder_y: float
    right_shoulder_score: float
    # Left elbow
    left_elbow_x: float
    left_elbow_y: float
    left_elbow_score: float
    # Right elbow
    right_elbow_x: float
    right_elbow_y: float
    right_elbow_score: float
    # Left wrist
    left_wrist_x: float
    left_wrist_y: float
    left_wrist_score: float
    # Right wrist
    right_wrist_x: float
    right_wrist_y: float
    right_wrist_score: float
    # Left hip
    left_hip_x: float
    left_hip_y: float
    left_hip_score: float
    # Right hip
    right_hip_x: float
    right_hip_y: float
    right_hip_score: float
    # Left knee
    left_knee_x: float
    left_knee_y: float
    left_knee_score: float
    # Right knee
    right_knee_x: float
    right_knee_y: float
    right_knee_score: float
    # Left ankle
    left_ankle_x: float
    left_ankle_y: float
    left_ankle_score: float
    # Right ankle
    right_ankle_x: float
    right_ankle_y: float
    right_ankle_score: float
