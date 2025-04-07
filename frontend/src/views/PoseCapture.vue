<template>
  <div class="pose-capture-container">
    <h1>Pose Capture</h1>
    <div class="video-wrapper">
      <video ref="videoElement" class="video-feed" autoplay muted></video>
      <canvas ref="canvasElement" class="pose-overlay"></canvas>
    </div>
    <div class="controls">
      <button @click="startCapture" :disabled="isCapturing">Start Capture</button>
      <button @click="stopCapture" :disabled="!isCapturing">Stop</button>
      <div v-if="errorMessage" class="error-message">{{ errorMessage }}</div>
    </div>
  </div>
</template>

<script setup>
import { ref, onBeforeUnmount } from 'vue'
import * as tf from '@tensorflow/tfjs'
import * as poseDetection from '@tensorflow-models/pose-detection'
import apiClient from '../services/apiClient.js'
import config from '../config.js'

const KEYPOINT_NAMES = [
  'nose',
  'left_eye',
  'right_eye',
  'left_ear',
  'right_ear',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
  'left_hip',
  'right_hip',
  'left_knee',
  'right_knee',
  'left_ankle',
  'right_ankle'
]

const THROTTLE_TIME = 500 // 500ms between sends
let lastSent = 0

const videoElement = ref(null)
const canvasElement = ref(null)
const isCapturing = ref(false)
const errorMessage = ref(null)
let detector = null
let animationFrameId = null

// Initialize MoveNet detector
const initializeDetector = async () => {
  try {
    await tf.ready()
    detector = await poseDetection.createDetector(
      poseDetection.SupportedModels.MoveNet,
      {
        modelType: poseDetection.movenet.modelType.SINGLEPOSE_THUNDER,
      }
    )
  } catch (error) {
    handleError('Failed to initialize pose detector', error)
  }
}

// Setup camera stream
const setupCamera = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 720, height: 405 },
      aspectRatio: { ideal: 16/9 }

    })
    videoElement.value.srcObject = stream
    await new Promise((resolve) => {
      videoElement.value.onloadedmetadata = () => resolve()
    })
    setupCanvas()
  } catch (error) {
    handleError('Camera access denied', error)
  }
}

const setupCanvas = () => {
  const canvas = canvasElement.value
  canvas.width = videoElement.value.videoWidth
  canvas.height = videoElement.value.videoHeight
}

// Main detection loop
const detectPose = async () => {
  if (!detector || !isCapturing.value) return

  try {
    const poses = await detector.estimatePoses(videoElement.value)
    drawSkeleton(poses)
    await processKeypoints(poses)
    animationFrameId = requestAnimationFrame(detectPose)
  } catch (error) {
    handleError('Pose detection failed', error)
  }
}

// Drawing utilities
const drawSkeleton = (poses) => {
  const ctx = canvasElement.value.getContext('2d')
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height)

  poses.forEach(pose => {
    pose.keypoints.forEach(kp => {
      if (kp.score > 0.3) {
        drawKeypoint(ctx, kp)
      }
    })
    drawConnections(ctx, pose)
  })
}

const drawKeypoint = (ctx, keypoint) => {
  ctx.beginPath()
  ctx.arc(keypoint.x, keypoint.y, 5, 0, 2 * Math.PI)
  ctx.fillStyle = '#FF0000'
  ctx.fill()
}

const drawConnections = (ctx, pose) => {
  const CONNECTIONS = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 11], [6, 12], [11, 12],
    [5, 7], [7, 9], [6, 8], [8, 10],
    [11, 13], [13, 15], [12, 14], [14, 16]
  ]

  ctx.lineWidth = 2
  ctx.strokeStyle = 'rgba(0, 150, 255, 0.7)'

  CONNECTIONS.forEach(([i, j]) => {
    const kp1 = pose.keypoints[i]
    const kp2 = pose.keypoints[j]
    if (kp1.score > 0.3 && kp2.score > 0.3) {
      ctx.beginPath()
      ctx.moveTo(kp1.x, kp1.y)
      ctx.lineTo(kp2.x, kp2.y)
      ctx.stroke()
    }
  })
}

// Process and send keypoints
const processKeypoints = async (poses) => {
  if (poses.length === 0) return

  const now = Date.now()
  if (now - lastSent < THROTTLE_TIME) return

  const keypoints = poses[0].keypoints.map((kp, index) => ({
    x: kp.x / canvasElement.value.width,
    y: kp.y / canvasElement.value.height,
    score: kp.score,
    name: KEYPOINT_NAMES[index]
  }))

  try {
    await apiClient.post(config.VUE_APP_POSE_SAVE_KEYPOINTS, {
      timestamp: now,
      keypoints
    })
    lastSent = now
  } catch (error) {
    handleError('Failed to save keypoints', error)
  }
}

// Control handlers
const startCapture = async () => {
  try {
    if (!detector) await initializeDetector()
    if (!videoElement.value.srcObject) await setupCamera()
    isCapturing.value = true
    detectPose()
  } catch (error) {
    handleError('Failed to start capture', error)
  }
}

const stopCapture = () => {
  isCapturing.value = false
  if (animationFrameId) cancelAnimationFrame(animationFrameId)
}

// Error handling
const handleError = (message, error) => {
  console.error(message, error)
  errorMessage.value = `${message}: ${error.message}`
  stopCapture()
}

// Cleanup
onBeforeUnmount(() => {
  stopCapture()
  if (videoElement.value.srcObject) {
    videoElement.value.srcObject.getTracks().forEach(track => track.stop())
  }
})
</script>

<style scoped>
.pose-capture-container {
  padding: 2rem;
  max-width: 800px;
  margin: 0 auto;
}

.video-wrapper {
  position: relative;
  width: 640px;
  height: 480px;
  margin: 1rem auto;
}

.video-feed {
  position: absolute;
  left: 0;
  top: 0;
}

.pose-overlay {
  position: absolute;
  left: 0;
  top: 0;
  pointer-events: none;
}

.controls {
  margin-top: 1rem;
  text-align: center;
}

button {
  margin: 0 0.5rem;
  padding: 0.5rem 1rem;
  background: #007bff;
  color: white;
  border: none;
  border-radius: 4px;
  cursor: pointer;
}

button:disabled {
  background: #6c757d;
  cursor: not-allowed;
}

.error-message {
  color: #dc3545;
  margin-top: 1rem;
}
</style>
