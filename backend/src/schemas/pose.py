from pydantic import BaseModel

class Keypoint(BaseModel):
    x: float
    y: float
    score: float
    name: str 

class PoseDataCreate(BaseModel):
    timestamp: int
    keypoints: list[Keypoint]  