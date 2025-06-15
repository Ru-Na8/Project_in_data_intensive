import * as tf from '@tensorflow/tfjs'
import config from '../config'

class VideoQualityService {
  constructor() {
    this.model = null
    this.scalerParams = null
    this.isInitialized = false
    this.N_JOINTS = 17
    this.NUM_FRAMES = 15

    // Define keypoint order matching CSV columns
    this.KEYPOINT_NAMES = [
      "nose", "left_eye", "right_eye", "left_ear", "right_ear",
      "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
      "left_wrist", "right_wrist", "left_hip", "right_hip",
      "left_knee", "right_knee", "left_ankle", "right_ankle"
    ]
  }

  async initialize() {
    if (this.isInitialized) return

    try {
      // Load the Quality Dense Model (TensorFlow.js format)
      console.log('Loading Quality Dense model from:', config.VIDEO_QUALITY_MODEL)
      this.model = await tf.loadLayersModel(config.VIDEO_QUALITY_MODEL)
      console.log('✅ Quality Dense model loaded successfully')

      // Load the scaler parameters
      console.log('Loading quality scaler from:', config.VIDEO_QUALITY_SCALER)
      const scalerResponse = await fetch(config.VIDEO_QUALITY_SCALER)
      if (!scalerResponse.ok) {
        throw new Error(`Failed to load scaler: ${scalerResponse.status} ${scalerResponse.statusText}`)
      }

      this.scalerParams = await scalerResponse.json()
      console.log('✅ Quality scaler loaded successfully')
      // In JavaScript - after loading scaler
      console.log('🔍 JS Scaler n_features:', this.scalerParams.n_features_in)
      console.log('🔍 JS Scaler mean (first 10):', this.scalerParams.mean.slice(0, 10))
      console.log('🔍 JS Scaler scale (first 10):', this.scalerParams.scale.slice(0, 10))

      this.isInitialized = true
      console.log('🚀 VideoQualityService initialization complete')

    } catch (error) {
      console.error('❌ Failed to initialize VideoQualityService:', error)
      throw error
    }
  }

  /**
   * Flatten frames into a DataFrame-like structure matching Python implementation
   * @param {Array} frames - Array of pose detection results
   * @returns {Object} - Flattened data object with keys like 'x_joint0_frame0'
   */
  // Add debugging to flattenFramesToDataFrame method

flattenFramesToDataFrame(frames) {
  console.log('🔍 Input frames length:', frames.length)
  console.log('🔍 First frame structure:', frames[0])

  if (frames[0] && frames[0].keypoints) {
    console.log('🔍 First frame keypoints length:', frames[0].keypoints.length)
    console.log('🔍 First 3 keypoints:', frames[0].keypoints.slice(0, 3))
  }

  const data = {}

  // Ensure we have exactly NUM_FRAMES
  const paddedFrames = [...frames]
  while (paddedFrames.length < this.NUM_FRAMES) {
    paddedFrames.push(frames[frames.length - 1] || { keypoints: [] })
  }

  console.log('🔍 Padded frames length:', paddedFrames.length)

  // Create flattened structure matching Python's CSV columns
  for (let f = 0; f < this.NUM_FRAMES; f++) {
    const frame = paddedFrames[f]
    const keypoints = frame?.keypoints || []

    let frameConfSum = 0

    // Process keypoints in the order defined by KEYPOINT_NAMES
    for (let j = 0; j < this.N_JOINTS; j++) {
      const kp = keypoints[j] || { x: 0, y: 0, score: 0 }

      // Create column names matching Python implementation
      data[`x_joint${j}_frame${f}`] = kp.x || 0
      data[`y_joint${j}_frame${f}`] = kp.y || 0
      data[`kp_conf_joint${j}_frame${f}`] = (kp.score || 0)

      frameConfSum += kp.score || 0
    }

    // Store pose confidence for each frame
    data[`pose_conf_frame${f}`] = frameConfSum / this.N_JOINTS
  }

  // Debug the flattened data
  console.log('🔍 Sample flattened data keys:', Object.keys(data).slice(0, 20))
  console.log('🔍 First frame pose confidence:', data['pose_conf_frame0'])
  console.log('🔍 First joint x coord frame 0:', data['x_joint0_frame0'])
  console.log('🔍 First joint score frame 0:', data['kp_conf_joint0_frame0'])

  // Compare with Python expected format - show first few values
  const pythonStyleCheck = {
    'First 5 x coords': [
      data['x_joint0_frame0'], data['x_joint1_frame0'], data['x_joint2_frame0'],
      data['x_joint3_frame0'], data['x_joint4_frame0']
    ],
    'First 5 y coords': [
      data['y_joint0_frame0'], data['y_joint1_frame0'], data['y_joint2_frame0'],
      data['y_joint3_frame0'], data['y_joint4_frame0']
    ],
    'First 5 confidences': [
      data['kp_conf_joint0_frame0'], data['kp_conf_joint1_frame0'], data['kp_conf_joint2_frame0'],
      data['kp_conf_joint3_frame0'], data['kp_conf_joint4_frame0']
    ],
    'First 5 pose confidences': [
      data['pose_conf_frame0'], data['pose_conf_frame1'], data['pose_conf_frame2'],
      data['pose_conf_frame3'], data['pose_conf_frame4']
    ]
  }

  console.log('🔍 Python-style data check:', pythonStyleCheck)

  return data
}

  /**
   * Extract quality features from flattened data (matches Python implementation exactly)
   * @param {Object} df - Flattened data object
   * @returns {Float32Array} - Feature array
   */
  extractQualityFeatures(df) {
    const features = []

    // Reshape data for processing
    const nJoints = this.N_JOINTS
    const nFrames = this.NUM_FRAMES

    // Extract coordinates and confidences into arrays matching Python structure
    const xCoords = new Array(nJoints * nFrames)
    const yCoords = new Array(nJoints * nFrames)
    const jointConfs = new Array(nJoints * nFrames)
    const poseConfs = new Array(nFrames)

    // Fill arrays from flattened data
    for (let j = 0; j < nJoints; j++) {
      for (let f = 0; f < nFrames; f++) {
        const idx = j * nFrames + f
        xCoords[idx] = df[`x_joint${j}_frame${f}`]
        yCoords[idx] = df[`y_joint${j}_frame${f}`]
        jointConfs[idx] = df[`kp_conf_joint${j}_frame${f}`]
      }
    }

    for (let f = 0; f < nFrames; f++) {
      poseConfs[f] = df[`pose_conf_frame${f}`]
    }

    // Reshape into 2D arrays for easier processing
    const coords = new Array(nJoints).fill(null).map(() =>
      new Array(nFrames).fill(null).map(() => ({ x: 0, y: 0 }))
    )
    const jointConfidences = new Array(nJoints).fill(null).map(() =>
      new Array(nFrames).fill(0)
    )

    for (let j = 0; j < nJoints; j++) {
      for (let f = 0; f < nFrames; f++) {
        const idx = j * nFrames + f
        coords[j][f] = { x: xCoords[idx], y: yCoords[idx] }
        jointConfidences[j][f] = jointConfs[idx]
      }
    }

    // === 1. POSE CONFIDENCE STATISTICS ===
    features.push(
      this.mean(poseConfs),                    // Average pose confidence
      Math.min(...poseConfs),                  // Worst frame confidence
      Math.max(...poseConfs),                  // Best frame confidence
      this.std(poseConfs),                     // Confidence consistency
      this.median(poseConfs),                  // Median confidence
      this.percentile(poseConfs, 25),          // 25th percentile
      this.percentile(poseConfs, 75),          // 75th percentile
      poseConfs.filter(c => c < 0.3).length / poseConfs.length,  // Low confidence fraction
      poseConfs.filter(c => c < 0.5).length / poseConfs.length,  // Medium confidence fraction
      poseConfs.filter(c => c > 0.8).length / poseConfs.length,  // High confidence fraction
    )

    // === 2. JOINT CONFIDENCE STATISTICS ===
    const allJointConfs = jointConfs
    features.push(
      this.mean(allJointConfs),                      // Average joint confidence
      Math.min(...allJointConfs),                    // Minimum joint confidence
      Math.max(...allJointConfs),                    // Maximum joint confidence
      this.std(allJointConfs),                       // Standard deviation
      this.median(allJointConfs),                    // Median joint confidence
      this.percentile(allJointConfs, 25),            // 25th percentile
      this.percentile(allJointConfs, 75),            // 75th percentile
      allJointConfs.filter(c => c < 0.3).length / allJointConfs.length,  // Low confidence fraction
      allJointConfs.filter(c => c < 0.5).length / allJointConfs.length,  // Medium confidence fraction
      allJointConfs.filter(c => c > 0.8).length / allJointConfs.length,  // High confidence fraction
    )

    // Per-joint confidence statistics
    const jointConfMeans = jointConfidences.map(confs => this.mean(confs))
    const jointConfStds = jointConfidences.map(confs => this.std(confs))

    features.push(
      Math.min(...jointConfMeans),                   // Least confident joint
      Math.max(...jointConfMeans),                   // Most confident joint
      this.std(jointConfMeans),                      // Variation in joint confidence
      jointConfMeans.filter(m => m < 0.3).length,   // Number of low-confidence joints
    )

    // Confidence stability metrics
    features.push(
      this.mean(jointConfStds),                      // Average joint confidence stability
      Math.max(...jointConfStds),                    // Most unstable joint confidence
      jointConfStds.filter(s => s > 0.2).length,    // Count of unstable joint confidences
    )

    // === 3. STABILITY METRICS ===
    const positionVars = []
    const weightedVars = []

    for (let j = 0; j < nJoints; j++) {
      const xCoordsJoint = coords[j].map(p => p.x)
      const yCoordsJoint = coords[j].map(p => p.y)

      const xVar = this.variance(xCoordsJoint)
      const yVar = this.variance(yCoordsJoint)
      const positionVariance = (xVar + yVar) / 2
      positionVars.push(positionVariance)

      // Weighted variance
      let jointWeightedVar = 0
      for (let f = 1; f < nFrames; f++) {
        const confWeight = jointConfidences[j][f]
        if (confWeight > 0) {
          const dx = coords[j][f].x - coords[j][f-1].x
          const dy = coords[j][f].y - coords[j][f-1].y
          jointWeightedVar += (dx*dx + dy*dy) * confWeight
        }
      }
      weightedVars.push(jointWeightedVar / nFrames)
    }

    features.push(
      this.mean(positionVars),                       // Average position stability
      Math.max(...positionVars),                     // Most unstable joint
      this.std(positionVars),                        // Stability consistency
      positionVars.filter(v => v > 0.01).length,    // Unstable joints count
      this.percentile(positionVars, 90),             // 90th percentile instability
      this.mean(weightedVars),                       // Confidence-weighted instability
      Math.max(...weightedVars),                     // Max confidence-weighted instability
    )

    // === 4. FRAME-TO-FRAME MOVEMENT ===
    const frameDiffs = []
    const confWeightedDiffs = []

    for (let j = 0; j < nJoints; j++) {
      for (let f = 1; f < nFrames; f++) {
        const p1 = coords[j][f-1]
        const p2 = coords[j][f]

        if ((p1.x !== 0 || p1.y !== 0) && (p2.x !== 0 || p2.y !== 0)) {
          const dx = p2.x - p1.x
          const dy = p2.y - p1.y
          const diff = Math.sqrt(dx*dx + dy*dy)
          frameDiffs.push(diff)

          const avgConf = (jointConfidences[j][f] + jointConfidences[j][f-1]) / 2
          confWeightedDiffs.push(diff * avgConf)
        }
      }
    }

    if (frameDiffs.length > 0) {
      features.push(
        this.mean(frameDiffs),                        // Average movement
        this.std(frameDiffs),                         // Movement consistency
        Math.max(...frameDiffs),                      // Maximum movement
        this.percentile(frameDiffs, 90),              // 90th percentile movement
      )
      if (confWeightedDiffs.length > 0) {
        features.push(
          this.mean(confWeightedDiffs),               // Confidence-weighted movement
          Math.max(...confWeightedDiffs),             // Max confidence-weighted movement
        )
      } else {
        features.push(0, 0)
      }
    } else {
      features.push(0, 0, 0, 0, 0, 0)
    }

    // === 5. JOINT RELATIONSHIPS ===
    const jointPairs = [[0, 5], [0, 6], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10]]

    for (const [j1, j2] of jointPairs) {
      const dists = []
      const confWeightedDists = []

      for (let f = 0; f < nFrames; f++) {
        const p1 = coords[j1][f]
        const p2 = coords[j2][f]

        if ((p1.x !== 0 || p1.y !== 0) && (p2.x !== 0 || p2.y !== 0)) {
          const dx = p2.x - p1.x
          const dy = p2.y - p1.y
          const dist = Math.sqrt(dx*dx + dy*dy)
          dists.push(dist)

          const pairConf = (jointConfidences[j1][f] + jointConfidences[j2][f]) / 2
          confWeightedDists.push(dist * pairConf)
        }
      }

      if (dists.length > 0) {
        features.push(
          this.mean(dists),                           // Average distance
          this.std(dists),                            // Distance consistency
        )
        if (confWeightedDists.length > 0) {
          features.push(this.mean(confWeightedDists)) // Confidence-weighted distance
        } else {
          features.push(0)
        }
      } else {
        features.push(0, 0, 0)
      }
    }

    // === 6. GEOMETRIC CONSISTENCY ===
    const centerCoords = []

    for (let f = 0; f < nFrames; f++) {
      const validJoints = []
      for (let j = 0; j < nJoints; j++) {
        const p = coords[j][f]
        if (p.x !== 0 || p.y !== 0) {
          validJoints.push(p)
        }
      }

      if (validJoints.length > 3) {
        const xCenter = this.mean(validJoints.map(p => p.x))
        const yCenter = this.mean(validJoints.map(p => p.y))
        centerCoords.push({ x: xCenter, y: yCenter })
      }
    }

    if (centerCoords.length > 2) {
      const xCenterVar = this.variance(centerCoords.map(c => c.x))
      const yCenterVar = this.variance(centerCoords.map(c => c.y))
      features.push(
        (xCenterVar + yCenterVar) / 2,               // Center stability
        Math.max(xCenterVar, yCenterVar),            // Worst center axis
      )
    } else {
      features.push(999, 999)
    }

    // === 7. JOINT OCCLUSION ESTIMATION ===
    const jointPresence = []
    const jointOcclusionConf = []

    for (let j = 0; j < nJoints; j++) {
      let presentCount = 0
      let lowConfCount = 0

      for (let f = 0; f < nFrames; f++) {
        const p = coords[j][f]
        if (p.x !== 0 || p.y !== 0) presentCount++
        if (jointConfidences[j][f] < 0.3) lowConfCount++
      }

      jointPresence.push(presentCount / nFrames)
      jointOcclusionConf.push(lowConfCount / nFrames)
    }

    features.push(
      this.mean(jointPresence),                      // Average joint presence
      Math.min(...jointPresence),                   // Least present joint
      jointPresence.filter(p => p < 0.5).length,    // Number of mostly missing joints
      jointPresence.filter(p => p > 0.9).length,    // Number of consistently present joints
      this.mean(jointOcclusionConf),                // Average joint occlusion by confidence
      jointOcclusionConf.filter(o => o > 0.5).length, // Joints frequently with low confidence
    )

    // === 8. JOINT COORDINATE DISTRIBUTION ===
    const allX = []
    const allY = []

    for (let j = 0; j < nJoints; j++) {
      for (let f = 0; f < nFrames; f++) {
        if (coords[j][f].x !== 0) allX.push(coords[j][f].x)
        if (coords[j][f].y !== 0) allY.push(coords[j][f].y)
      }
    }

    const xRange = allX.length > 0 ? Math.max(...allX) - Math.min(...allX) : 0
    const yRange = allY.length > 0 ? Math.max(...allY) - Math.min(...allY) : 0

    features.push(
      xRange,                                        // Horizontal range
      yRange,                                        // Vertical range
      xRange * yRange                                // Area covered
    )

    // === 9. CONFIDENCE-POSITION CORRELATION ===
    const confPosCorrs = []

    for (let j = 0; j < nJoints; j++) {
      const posDiffs = []
      const confs = []

      for (let f = 1; f < nFrames; f++) {
        const p1 = coords[j][f-1]
        const p2 = coords[j][f]

        if ((p1.x !== 0 || p1.y !== 0) && (p2.x !== 0 || p2.y !== 0)) {
          const dx = p2.x - p1.x
          const dy = p2.y - p1.y
          const posDiff = Math.sqrt(dx*dx + dy*dy)
          const avgConf = (jointConfidences[j][f] + jointConfidences[j][f-1]) / 2

          posDiffs.push(posDiff)
          confs.push(avgConf)
        }
      }

      if (posDiffs.length > 3) {
        try {
          const corr = this.correlation(posDiffs, confs)
          confPosCorrs.push(corr)
        } catch {
          confPosCorrs.push(0)
        }
      } else {
        confPosCorrs.push(0)
      }
    }

    if (confPosCorrs.length > 0) {
      features.push(
        this.mean(confPosCorrs),                     // Average confidence-position correlation
        Math.min(...confPosCorrs),                   // Minimum correlation
        Math.max(...confPosCorrs),                   // Maximum correlation
      )
    } else {
      features.push(0, 0, 0)
    }

    return new Float32Array(features)
  }

  /**
   * Scale features using loaded scaler parameters
   * @param {Float32Array} features
   * @returns {Float32Array}
   */
  scaleFeatures(features) {
    if (!this.scalerParams || !this.scalerParams.mean || !this.scalerParams.scale) {
      throw new Error('Scaler parameters not loaded properly')
    }

    const { mean, scale, n_features_in } = this.scalerParams
    const scaledFeatures = new Float32Array(n_features_in)

    // Handle feature length mismatch by padding or truncating
    // eslint-disable-next-line camelcase
    for (let i = 0; i < n_features_in; i++) {
      if (i < features.length) {
        const rawValue = features[i]
        const meanValue = mean[i] || 0
        const scaleValue = scale[i] || 1
        scaledFeatures[i] = scaleValue === 0 ? 0 : (rawValue - meanValue) / scaleValue
      } else {
        // Pad with zeros if features array is shorter
        scaledFeatures[i] = 0
      }
    }

    return scaledFeatures
  }

  /**
   * Assess video quality from pose detection frames
   * @param {Array} frames - Array of pose detection results
   * @returns {Object} - { qualityScore, avgPoseConfidence, category }
   */
  async assessQuality(frames) {
    if (!this.isInitialized) {
      await this.initialize()
    }

    // 1. Flatten frames to DataFrame-like structure
    const df = this.flattenFramesToDataFrame(frames)

    // 2. Extract quality features
    const features = this.extractQualityFeatures(df)
    // In JavaScript - log the features before scaling
    console.log('Features before scaling:', Array.from(features))

    // 3. Scale features
    const scaledFeatures = this.scaleFeatures(features)

    // 4. Run inference
    const input = tf.tensor2d([scaledFeatures], [1, scaledFeatures.length])
    let prediction

    try {
      const output = this.model.predict(input)
      prediction = await output.data()
      console.log(output.dtype);
      console.log(await output.data());
      output.dispose()

    } finally {
      input.dispose()
    }

    const qualityScore = prediction[0] * 0.5

    // Calculate average pose confidence
    const avgPoseConfidence = this.calculateAvgPoseConfidence(frames)

    let category
    if (qualityScore < 2.7) {
      category = 'reject'
    } else if (qualityScore >= 4 && avgPoseConfidence >= 0.50) {
      category = 'accept'
    } else if (qualityScore >= 2.7 && avgPoseConfidence >= 0.50) {
      category = 'warning'
    } else {
      category = 'reject'
    }
    return {
      qualityScore,
      avgPoseConfidence,
      category
    }
  }

  // Helper methods
  mean(arr) {
    return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0
  }

  std(arr) {
    if (arr.length === 0) return 0
    const m = this.mean(arr)
    const variance = arr.reduce((acc, val) => acc + Math.pow(val - m, 2), 0) / arr.length
    return Math.sqrt(variance)
  }

  variance(arr) {
    if (arr.length === 0) return 0
    const m = this.mean(arr)
    return arr.reduce((acc, val) => acc + Math.pow(val - m, 2), 0) / arr.length
  }

  median(arr) {
    if (arr.length === 0) return 0
    const sorted = [...arr].sort((a, b) => a - b)
    const mid = Math.floor(sorted.length / 2)
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
  }

  percentile(arr, p) {
    if (arr.length === 0) return 0
    const sorted = [...arr].sort((a, b) => a - b)
    const index = (p / 100) * (sorted.length - 1)
    const lower = Math.floor(index)
    const upper = Math.ceil(index)
    const weight = index % 1
    return lower === upper ? sorted[lower] : sorted[lower] * (1 - weight) + sorted[upper] * weight
  }

  correlation(x, y) {
    if (x.length !== y.length || x.length === 0) return 0

    const xMean = this.mean(x)
    const yMean = this.mean(y)

    let num = 0
    let xSq = 0
    let ySq = 0

    for (let i = 0; i < x.length; i++) {
      const xDiff = x[i] - xMean
      const yDiff = y[i] - yMean
      num += xDiff * yDiff
      xSq += xDiff * xDiff
      ySq += yDiff * yDiff
    }

    const denom = Math.sqrt(xSq * ySq)
    return denom === 0 ? 0 : num / denom
  }

  calculateAvgPoseConfidence(frames) {
    let totalConf = 0
    let count = 0

    frames.forEach(frame => {
      if (frame && frame.keypoints) {
        frame.keypoints.forEach(kp => {
          totalConf += kp.score || 0
          count++
        })
      }
    })

    return count > 0 ? totalConf / count : 0
  }
}

export default new VideoQualityService()
