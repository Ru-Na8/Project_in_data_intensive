const config = {
  VUE_APP_API_URL: 'http://localhost:5000',
  VUE_APP_EXPERT_SCORE_PREDICT: '/api/v1/expert-score/predict',
  VUE_APP_WEAKEST_LINK_PREDICT: '/api/v1/weakest-link/predict',
  VUE_APP_POSE_SAVE_KEYPOINTS: '/api/v1/pose/save-keypoints',
  VUE_APP_POSE_GENERATE_SKELETON: '/api/v1/pose/generate-skeleton',
  VIDEO_QUALITY_MODEL: '/models/model.json',
  VIDEO_QUALITY_SCALER: '/scalers/quality_scaler.json'
}

export default config
