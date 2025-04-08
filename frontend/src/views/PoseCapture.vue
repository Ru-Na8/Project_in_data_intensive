<template>
  <div class="pose-capture-container">

    <div class="title-header">
      <h1>Pose Capture</h1>
      <img src="/video-upload.png" alt="video-upload icon" class="title-icon" />
  </div>



    <!-- Video Upload -->
    <div class="video-upload-wrapper">
      <input type="file" accept="video/*" @change="handleVideoUpload" hidden ref="fileInput">
      <button @click="$refs.fileInput.click()" class="upload-button">
        Choose Video File
      </button>

      <div v-if="uploadedVideo" class="video-preview">
        <video ref="uploadedVideoElement" controls class="uploaded-video"></video>
        <canvas ref="uploadedCanvas" class="pose-overlay"></canvas>
      </div>
    </div>

    <!-- Controls -->
    <div class="controls">
      <button v-if="uploadedVideo" @click="processUploadedVideo"
      :disabled="isProcessing">
  {{ isProcessing ? 'Processing...' : 'Analyze Video' }}
</button>


      <div v-if="errorMessage" class="error-message">
        {{ errorMessage }}
        <button @click="errorMessage = null" class="close-error">×</button>
      </div>
      <div v-if="progress" class="progress-bar">
        <div class="progress" :style="{ width: progress + '%' }"></div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onBeforeUnmount, onMounted, nextTick } from 'vue'
import * as tf from '@tensorflow/tfjs'
import * as poseDetection from '@tensorflow-models/pose-detection'
import apiClient from '../services/apiClient.js'
import config from '../config.js'


const uploadedVideo = ref(null)
const isProcessing = ref(false)
const progress = ref(0)
const uploadedVideoElement = ref(null)
const uploadedCanvas = ref(null)
const errorMessage = ref(null)
const fileInput = ref(null)
let detector = null
let uploadFrameNumber = 0
let resizeObserver = null

// Initialize the MoveNet pose detector

const initializeDetector = async () => {
  if (!detector) {
    await tf.ready()
    detector = await poseDetection.createDetector(
      poseDetection.SupportedModels.MoveNet,
      { modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
    )
  }
}

const handleVideoUpload = async (event) => {
  if (uploadedVideo.value) {
    URL.revokeObjectURL(uploadedVideo.value)
    uploadedVideo.value = null
  }
  errorMessage.value = null

  const file = event.target.files[0]
  if (!file) {
    handleError('No file selected', new Error('Please choose a video file'))
    return
  }

  const videoExtensions = ['.mp4', '.webm', '.ogg', '.mov', '.avi', '.mkv']
  const isVideo = file.type.startsWith('video/') ||
                  videoExtensions.some(ext => file.name.toLowerCase().endsWith(ext))

  if (!isVideo) {
    handleError('Invalid file type', new Error('Please upload a video file'))
    fileInput.value.value = '' // Clear invalid file
    return
  }

  try {
    const url = URL.createObjectURL(file)
    uploadedVideo.value = url

    await nextTick()

    const video = uploadedVideoElement.value
    const canvas = uploadedCanvas.value

    if (!video || !canvas) {
      throw new Error('Video elements not found')
    }

    video.src = url
    video.load()

    await new Promise((resolve, reject) => {
      video.onloadedmetadata = () => {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
        resizeObserver.observe(video)
        resolve()
      }
      video.onerror = reject
      setTimeout(() => reject(new Error('Video loading timed out')), 10000)
    })
  } catch (error) {
    handleError('Video upload failed', error)
    fileInput.value.value = '' // Clear on error
    clearUpload()
  }
}

// Process the uploaded video frame by frame
const processUploadedVideo = async () => {
  if (!uploadedVideo.value) return

  isProcessing.value = true
  progress.value = 0
  uploadFrameNumber = 0

  try {
    await initializeDetector()
    const video = uploadedVideoElement.value
    video.currentTime = 0

    const frameInterval = 1000 / 30 // 30fps
    let lastProcessed = 0

    const processFrame = async (timestamp) => {
      if (!isProcessing.value || video.ended) {
        isProcessing.value = false
        return
      }
      // Throttle processing to ~30fps
      if (timestamp - lastProcessed >= frameInterval) {
        // Detect poses in current video frame
        const poses = await detector.estimatePoses(video)
        await processVideoFrame(poses)
        drawSkeleton(poses)
        lastProcessed = timestamp
        progress.value = (video.currentTime / video.duration) * 100
      }

      requestAnimationFrame(processFrame)
    }

    await video.play()
    requestAnimationFrame(processFrame)
  } catch (error) {
    handleError('Video processing failed', error)
    isProcessing.value = false
  }
}

// Process individual video frame and send data to API
const processVideoFrame = async (poses) => {
  if (poses.length === 0) return

  // Normalize coordinates to canvas dimensions (0-1 range)
  const canvas = uploadedCanvas.value
  const keypoints = poses[0].keypoints
  const frameData = {
    FrameNo: uploadFrameNumber++,
    nose_x: keypoints[0].x / canvas.width,
    nose_y: keypoints[0].y / canvas.height,
    nose_score: keypoints[0].score,
    left_eye_x: keypoints[1].x / canvas.width,
    left_eye_y: keypoints[1].y / canvas.height,
    left_eye_score: keypoints[1].score,
    right_eye_x: keypoints[2].x / canvas.width,
    right_eye_y: keypoints[2].y / canvas.height,
    right_eye_score: keypoints[2].score,
    left_ear_x: keypoints[3].x / canvas.width,
    left_ear_y: keypoints[3].y / canvas.height,
    left_ear_score: keypoints[3].score,
    right_ear_x: keypoints[4].x / canvas.width,
    right_ear_y: keypoints[4].y / canvas.height,
    right_ear_score: keypoints[4].score,
    left_shoulder_x: keypoints[5].x / canvas.width,
    left_shoulder_y: keypoints[5].y / canvas.height,
    left_shoulder_score: keypoints[5].score,
    right_shoulder_x: keypoints[6].x / canvas.width,
    right_shoulder_y: keypoints[6].y / canvas.height,
    right_shoulder_score: keypoints[6].score,
    left_elbow_x: keypoints[7].x / canvas.width,
    left_elbow_y: keypoints[7].y / canvas.height,
    left_elbow_score: keypoints[7].score,
    right_elbow_x: keypoints[8].x / canvas.width,
    right_elbow_y: keypoints[8].y / canvas.height,
    right_elbow_score: keypoints[8].score,
    left_wrist_x: keypoints[9].x / canvas.width,
    left_wrist_y: keypoints[9].y / canvas.height,
    left_wrist_score: keypoints[9].score,
    right_wrist_x: keypoints[10].x / canvas.width,
    right_wrist_y: keypoints[10].y / canvas.height,
    right_wrist_score: keypoints[10].score,
    left_hip_x: keypoints[11].x / canvas.width,
    left_hip_y: keypoints[11].y / canvas.height,
    left_hip_score: keypoints[11].score,
    right_hip_x: keypoints[12].x / canvas.width,
    right_hip_y: keypoints[12].y / canvas.height,
    right_hip_score: keypoints[12].score,
    left_knee_x: keypoints[13].x / canvas.width,
    left_knee_y: keypoints[13].y / canvas.height,
    left_knee_score: keypoints[13].score,
    right_knee_x: keypoints[14].x / canvas.width,
    right_knee_y: keypoints[14].y / canvas.height,
    right_knee_score: keypoints[14].score,
    left_ankle_x: keypoints[15].x / canvas.width,
    left_ankle_y: keypoints[15].y / canvas.height,
    left_ankle_score: keypoints[15].score,
    right_ankle_x: keypoints[16].x / canvas.width,
    right_ankle_y: keypoints[16].y / canvas.height,
    right_ankle_score: keypoints[16].score
  }

  try {
    await apiClient.post(config.VUE_APP_POSE_SAVE_KEYPOINTS, frameData)
  } catch (error) {
    handleError('Frame processing failed', error)
  }
}

const drawSkeleton = (poses) => {
  const canvas = uploadedCanvas.value
  if (!canvas) return

  const ctx = canvas.getContext('2d')
  const video = uploadedVideoElement.value
  ctx.clearRect(0, 0, video.videoWidth, video.videoHeight)

  poses.forEach(pose => {
    pose.keypoints.forEach(kp => {
      if (kp.score > 0.3) {
        ctx.beginPath()
        ctx.arc(kp.x, kp.y, 5, 0, 2 * Math.PI)
        ctx.fillStyle = '#FF0000'
        ctx.fill()
      }
    })
    drawConnections(ctx, pose)
  })
}

const drawConnections = (ctx, pose) => {
  const CONNECTIONS = [
    [0,1], [0,2], [1,3], [2,4], [5,6], [5,11], [6,12], [11,12],
    [5,7], [7,9], [6,8], [8,10], [11,13], [13,15], [12,14], [14,16]
  ]

  ctx.lineWidth = 2
  ctx.strokeStyle = 'rgba(0, 150, 255, 0.7)'

  CONNECTIONS.forEach(([i, j]) => {
    const kp1 = pose.keypoints[i]
    const kp2 = pose.keypoints[j]
    if (kp1?.score > 0.3 && kp2?.score > 0.3) {
      ctx.beginPath()
      ctx.moveTo(kp1.x, kp1.y)
      ctx.lineTo(kp2.x, kp2.y)
      ctx.stroke()
    }
  })
}

const clearUpload = () => {
  if (fileInput.value) {
    fileInput.value.value = ''
  }

  if (uploadedVideo.value) {
    URL.revokeObjectURL(uploadedVideo.value)
  }

  uploadedVideo.value = null
  isProcessing.value = false
  progress.value = 0
  uploadFrameNumber = 0
  errorMessage.value = null

  const video = uploadedVideoElement.value
  if (video) {
    video.pause()
    video.removeAttribute('src')
    video.load()
  }

  const canvas = uploadedCanvas.value
  if (canvas) {
    const ctx = canvas.getContext('2d')
    ctx?.clearRect(0, 0, canvas.width, canvas.height)
    canvas.width = 0
    canvas.height = 0
  }

  if (fileInput.value) {
    fileInput.value.value = ''
  }
}

const handleError = (message, error) => {
  console.error(message, error)
  errorMessage.value = `${message}: ${error.message}`
  isProcessing.value = false
  setTimeout(() => {
    errorMessage.value = null
  }, 5000)
}

onMounted(() => {
  resizeObserver = new ResizeObserver(() => {
    const canvas = uploadedCanvas.value
    const video = uploadedVideoElement.value
    if (canvas && video) {
      canvas.style.width = video.offsetWidth + 'px'
      canvas.style.height = video.offsetHeight + 'px'
    }
  })
})

onBeforeUnmount(() => {
  clearUpload()
  if (detector) detector.dispose()
  if (resizeObserver) {
    resizeObserver.disconnect()
    resizeObserver = null
  }
})
</script>

<style scoped>
.pose-capture-container {
  padding: 2rem;
  max-width: 1000px;
  margin: 0 auto;
}

.video-upload-wrapper {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1rem;
  padding: 1rem;
}

.upload-button {
  padding: 0.75rem 1.5rem;
  background: #0071e3;
  color: white;
  border: none;
  border-radius: 4px;
  cursor: pointer;
  transition: background 0.2s;
}

.upload-button:hover {
  background: #0063cc;
}

.controls {
  margin-top: 1rem;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  border: none;
}

.error-message {
  color: #dc3545;
  margin-top: 1rem;
  padding: 0.5rem 1rem;
  background: #f8d7da;
  border-radius: 4px;
  position: relative;
  padding-right: 2rem;
}

.close-error {
  position: absolute;
  right: 0.5rem;
  top: 50%;
  transform: translateY(-50%);
  background: none;
  border: none;
  color: inherit;
  cursor: pointer;
  padding: 0 0.5rem;
}

.progress-bar {
  width: 100%;
  max-width: 500px;
  height: 8px;
  background: #e0e0e0;
  border-radius: 4px;
  margin: 1rem auto;
}

.progress {
  height: 100%;
  background: #0071e3;
  transition: width 0.3s ease;
}

.video-preview {
  position: relative;
  width: 100%;
  max-width: 1280px;
  display: inline-block;
  line-height: 0;
}

.uploaded-video {
  width: 100%;
  height: auto;
  border-radius: 8px;
  object-fit: contain;
}

.pose-overlay {
  position: absolute;
  top: 0;
  left: 0;
  pointer-events: none;
  width: 100%;
  height: 100%;
}

.title-header {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  justify-content: center;
  margin-bottom: 1.5rem;
}

.title-icon {
  width: 5%;
  height: auto;
  object-fit: contain;
}

@media (max-width: 768px) {
  .pose-capture-container {
    padding: 1rem;
  }

  .upload-button {
    width: 100%;
    padding: 1rem;
  }
}
</style>
