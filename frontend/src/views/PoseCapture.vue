<template>
  <div class="pose-capture-container">
    <!-- ── Header ── -->
    <div class="title-header">
      <h1>Pose Capture</h1>
      <img src="/video-upload.png" alt="video icon" class="title-icon" />
    </div>

    <!-- ── Upload & preview ── -->
    <div class="video-upload-wrapper">
      <input
        type="file"
        accept="video/*"
        hidden
        ref="fileInput"
        @change="handleVideoUpload"
      />
      <button class="upload-button" @click="openFileDialog">
        Choose Video File
      </button>

      <!-- Quality check progress indicator -->
      <div v-if="isCheckingQuality" class="quality-check-progress">
        <div class="spinner"></div>
        <p>Analyzing video quality...</p>
      </div>

      <!-- Quality Assessment Result -->
      <QualityAssessment
        v-if="qualityAssessment"
        :assessment="qualityAssessment"
        @retry="clearUpload"
      />

      <!-- Hidden video element for quality assessment (always present but invisible) -->
      <video
        ref="uploadedVideoElement"
        style="display: none;"
        preload="metadata"
      ></video>

      <!-- Video Preview (only show if quality is acceptable AND assessment is complete) -->
      <div v-if="uploadedVideo && showVideoPlayer && qualityAssessment && qualityAssessment.category !== 'reject'" class="video-preview">
        <video
          ref="displayVideoElement"
          controls
          class="uploaded-video"
          :src="uploadedVideo"
        ></video>
        <canvas
          ref="uploadedCanvas"
          class="pose-overlay"
        ></canvas>
      </div>

      <!-- Message for rejected videos -->
      <div v-if="qualityAssessment && qualityAssessment.category === 'reject'" class="rejection-message">
        <p>This video doesn't meet the quality requirements for pose analysis.</p>
        <p>Please try uploading a different video with clearer pose visibility.</p>
      </div>
    </div>

    <!-- ── 3-D viewer with score overlay ── -->
    <div v-if="show3D" class="skeleton-viewer">
      <div
        ref="threeContainer"
        class="three-container"
      ></div>

      <!-- Exercise Score Component with close handler -->
      <ExerciseScore
        v-if="formAssessment"
        :assessment="formAssessment"
        class="score-overlay"
        @close="closeScoreCard"
      />
    </div>

    <!-- ── Controls (only show if quality is acceptable) ── -->
    <div v-if="!qualityAssessment || qualityAssessment.category !== 'reject'" class="controls">
      <div
        v-if="uploadedVideo && showVideoPlayer && qualityAssessment && qualityAssessment.category !== 'reject'"
        class="mode-toggle"
        style="margin:1rem 0"
      >
        <label>
          <input type="radio" v-model="mode" value="speed" />
          Speed
        </label>
        <label style="margin-left:1rem">
          <input type="radio" v-model="mode" value="accuracy" />
          Accuracy
        </label>

        <!-- show FPS & Step only in Accuracy -->
        <template v-if="mode==='accuracy'">
          <label style="margin-left:1rem">
            FPS:
            <input
              type="number"
              v-model.number="manualFps"
              min="1"
              style="width:4rem; margin-left:0.25rem"
            />
          </label>
          <label style="margin-left:1rem">
            Step:
            <input
              type="number"
              v-model.number="stepCount"
              min="1"
              style="width:3rem; margin-left:0.25rem"
            />
          </label>
        </template>
      </div>

      <button
        class="generate-button"
        v-if="uploadedVideo && showVideoPlayer && qualityAssessment && qualityAssessment.category !== 'reject'"
        :disabled="isProcessing"
        @click="processUploadedVideo"
      >
        {{ isProcessing ? 'Processing…' : 'Analyze Video' }}
      </button>

      <button
        v-if="sessionId && !isProcessing && showVideoPlayer"
        class="generate-button"
        @click="generateSkeleton"
      >
        Generate 3D Skeleton
      </button>

      <div v-if="errorMessage" class="error-message">
        {{ errorMessage }}
        <button class="close-error" @click="errorMessage = null">×</button>
      </div>

      <div v-if="progress" class="progress-bar">
        <div class="progress" :style="{ width: progress + '%' }"></div>
      </div>
    </div>
  </div>
</template>


<script setup>

/* ───────── Imports ───────── */
import { ref, nextTick, onMounted, onBeforeUnmount } from 'vue'
import * as tf from '@tensorflow/tfjs'
import * as poseDetection from '@tensorflow-models/pose-detection'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js'
import apiClient from '../services/apiClient.js'
import videoQualityService from '../services/videoQualityService.js'
import QualityAssessment from '../components/QualityAssessment.vue'
import ExerciseScore from '../components/ExerciseScore.vue'

/* ───────── Back-end endpoints ───────── */
const SAVE_KEYPOINTS_URL = '/api/v1/pose/save-keypoints'
const GENERATE_SKELETON_URL = '/api/v1/pose/generate-skeleton'

/* ───────── Reactives & refs ───────── */
const uploadedVideo        = ref(null)
const uploadedVideoElement = ref(null)
const displayVideoElement = ref(null)
const uploadedCanvas       = ref(null)
const fileInput            = ref(null)
const threeContainer       = ref(null)

const mode      = ref('speed')
const manualFps = ref(30)
const stepCount = ref(1)

const isProcessing = ref(false)
const progress     = ref(0)
const errorMessage = ref(null)
const sessionId    = ref(null)

const showVideo = ref(true)
const show3D    = ref(false)
const showVideoPlayer = ref(false)

// Quality assessment states
const isCheckingQuality = ref(false)
const qualityAssessment = ref(null)

// Form assessment state
const formAssessment = ref(null)

/* ───────── Pose-estimation internals ───────── */
let detector = null
let uploadFrameNumber = 0
let resizeObserver    = null

/* ───────── 3-D viewer internals ───────── */
let renderer, scene, camera, controls
let jointMeshes = []
let boneLines   = []
let animationId = null
let skeletonFrames = []   // array<frame>
let jointOrder     = []   // array<string>
let allConnections = []   // dynamic connections including neck

/* ───────── Constants ───────── */
const KEYPOINT_NAMES = [
  'nose','left_eye','right_eye','left_ear','right_ear',
  'left_shoulder','right_shoulder','left_elbow','right_elbow',
  'left_wrist','right_wrist','left_hip','right_hip',
  'left_knee','right_knee','left_ankle','right_ankle'
]

const CONNECTIONS_2D = [
  [0,1],[0,2],[1,3],[2,4],[5,6],[5,11],[6,12],[11,12],
  [5,7],[7,9],[6,8],[8,10],[11,13],[13,15],[12,14],[14,16]
]

const CONNECTIONS_3D = [
  [0,1],[0,3],
  [1,2],[3,4],
  [2,5],[4,6],
  [1,7],[3,8],[7,8],
  [7,9],[9,11],
  [8,10],[10,12]
]

// Neck connections will be added dynamically based on joint indices

/* ───────── Helpers ───────── */
const logError = (msg, err) => {
  console.error(msg, err)
  errorMessage.value = `${msg}: ${err.message}`
  isProcessing.value = false
  setTimeout(() => (errorMessage.value = null), 5000)
}

// Add these variables to your reactive section
const processingCanvas = ref(null)
const processingContext = ref(null)

// Close score card handler
const closeScoreCard = () => {
  formAssessment.value = null
}

// Update your initializeDetector function
const initializeDetector = async () => {
  if (!detector) {
    await tf.ready()

    // Create an offscreen canvas with optimal dimensions for MoveNet
    // LIGHTNING model optimal size is 192x192
    const canvas = document.createElement('canvas')
    canvas.width = 192
    canvas.height = 192
    processingCanvas.value = canvas
    processingContext.value = canvas.getContext('2d')

    detector = await poseDetection.createDetector(
      poseDetection.SupportedModels.MoveNet,
      {
        modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
        enableSmoothing: true,
      }
    )
  }
}

const openFileDialog = () => {
  if (fileInput.value) fileInput.value.value = ''
  fileInput.value.click()
}


// Updated assessVideoQuality - uses accuracy mode only as default
const assessVideoQuality = async (video) => {
  isCheckingQuality.value = true;
  qualityAssessment.value = null;

  try {
    await initializeDetector();

    const frames = [];

    // Create processing canvas
    const processingCanvas = document.createElement('canvas');
    processingCanvas.width = 192;
    processingCanvas.height = 192;
    const processingCtx = processingCanvas.getContext('2d');

    const videoWidth = video.videoWidth;
    const videoHeight = video.videoHeight;

    // ACCURACY MODE: Frame-by-frame extraction
    const fps = manualFps.value;
    const duration = video.duration;

    for (let frameIdx = 0; frameIdx < 15; frameIdx += stepCount.value) {
      const time = frameIdx / fps;
      if (time >= duration) break;

      await new Promise((resolve) => {
        const seekHandler = () => {
          video.removeEventListener('seeked', seekHandler);
          resolve();
        };
        video.addEventListener('seeked', seekHandler);
        video.currentTime = time;
      });

      // Video preprocessing with aspect ratio handling
      const videoAspect = videoWidth / videoHeight;
      const canvasAspect = 192 / 192;

      let drawWidth, drawHeight, offsetX, offsetY;

      if (videoAspect > canvasAspect) {
        drawWidth = 192;
        drawHeight = 192 / videoAspect;
        offsetX = 0;
        offsetY = (192 - drawHeight) / 2;
      } else {
        drawWidth = 192 * videoAspect;
        drawHeight = 192;
        offsetX = (192 - drawWidth) / 2;
        offsetY = 0;
      }

      processingCtx.fillStyle = 'black';
      processingCtx.fillRect(0, 0, 192, 192);
      processingCtx.drawImage(video, offsetX, offsetY, drawWidth, drawHeight);

      let poses = await detector.estimatePoses(processingCanvas);
      poses = applyConfidenceThreshold(poses, 0.3);

      const pose = poses[0] || { keypoints: [] };

      if (pose.keypoints && pose.keypoints.length > 0) {
        // Transform keypoints back to original video coordinates
        const transformedKeypoints = pose.keypoints.map(kp => ({
          x: ((kp.x - offsetX) / drawWidth) * videoWidth,
          y: ((kp.y - offsetY) / drawHeight) * videoHeight,
          score: kp.score || 0
        }));

        // Normalize for backend processing
        const normalizedKeypoints = transformedKeypoints.map(kp => ({
          x: kp.x / videoWidth,
          y: kp.y / videoHeight,
          score: kp.score
        }));

        frames.push({ keypoints: normalizedKeypoints });
      } else {
        frames.push({ keypoints: [] });
      }
    }

    console.log('🔍 DEBUG - Quality assessment extracted frames:', frames.length);
    if (frames[0]?.keypoints?.length > 0) {
      console.log('🔍 DEBUG - First frame, first keypoint:', frames[0].keypoints[0]);
    }

    const assessment = await videoQualityService.assessQuality(frames);
    qualityAssessment.value = assessment;

    console.log('Quality Assessment Result:', assessment);
    video.currentTime = 0;

  } catch (err) {
    logError('Quality assessment failed', err);
    qualityAssessment.value = {
      qualityScore: 2.5,
      avgPoseConfidence: 0.5,
      category: 'warning'
    };
  } finally {
    isCheckingQuality.value = false;
  }
};

/* ───────── Video upload & 2-D analysis ───────── */
const handleVideoUpload = async (e) => {
  sessionId.value = crypto.randomUUID().slice(0, 8)
  if (uploadedVideo.value) URL.revokeObjectURL(uploadedVideo.value)

  const file = e.target.files[0]
  if (!file?.type.startsWith('video/')) {
    logError('Invalid file', new Error('Please select a video file'))
    fileInput.value.value = ''
    return
  }

  // Reset states
  showVideo.value = true
  show3D.value = false
  showVideoPlayer.value = false // Don't show player yet
  disposeThreeJS()
  qualityAssessment.value = null

  uploadedVideo.value = URL.createObjectURL(file)
  await nextTick()

  // Set up the hidden video element for quality assessment
  const video = uploadedVideoElement.value
  const canvas = uploadedCanvas.value
  video.src = uploadedVideo.value

  await new Promise((res, rej) => {
    video.onloadedmetadata = async () => {
      // Perform quality assessment first
      await assessVideoQuality(video)

      // Only show video player and set up canvas if quality is acceptable
      if (qualityAssessment.value && qualityAssessment.value.category !== 'reject') {
        showVideoPlayer.value = true
        await nextTick()

        // Now set up canvas dimensions (canvas exists now)
        const canvas = uploadedCanvas.value
        if (canvas) {
          canvas.width = video.videoWidth
          canvas.height = video.videoHeight
        }

        // Set up the display video element
        const displayVideo = displayVideoElement.value
        if (displayVideo) {
          displayVideo.src = uploadedVideo.value
          resizeObserver.observe(displayVideo)
        }
      }

      res()
    }
    video.onerror = rej
  })
}


// Updated processUploadedVideo function
const processUploadedVideo = async () => {
  if (!uploadedVideo.value) return;
  isProcessing.value = true;
  progress.value     = 0;
  uploadFrameNumber  = 0;

  try {
    await initializeDetector();

    // Use the display video element instead of the hidden one
    const video = displayVideoElement.value || uploadedVideoElement.value;
    const duration = video.duration;

    // Create processing canvas for consistent 192x192 preprocessing
    const processingCanvas = document.createElement('canvas');
    processingCanvas.width = 192;
    processingCanvas.height = 192;
    const processingCtx = processingCanvas.getContext('2d');

    if (mode.value === 'speed') {
      video.currentTime = 0;
      uploadFrameNumber = 0;
      await video.play();

      const step = async () => {
        if (!isProcessing.value || video.ended) {
          isProcessing.value = false;
          return;
        }

        // Draw video frame to 192x192 canvas with padding (same as backend)
        const videoAspect = video.videoWidth / video.videoHeight;
        const canvasAspect = 192 / 192;

        let drawWidth, drawHeight, offsetX, offsetY;

        if (videoAspect > canvasAspect) {
          // Video is wider - fit to width, pad height
          drawWidth = 192;
          drawHeight = 192 / videoAspect;
          offsetX = 0;
          offsetY = (192 - drawHeight) / 2;
        } else {
          // Video is taller - fit to height, pad width
          drawWidth = 192 * videoAspect;
          drawHeight = 192;
          offsetX = (192 - drawWidth) / 2;
          offsetY = 0;
        }

        // Clear and draw with padding
        processingCtx.fillStyle = 'black';
        processingCtx.fillRect(0, 0, 192, 192);
        processingCtx.drawImage(video, offsetX, offsetY, drawWidth, drawHeight);

        // Run pose detection on processed canvas
        let poses = await detector.estimatePoses(processingCanvas);

        // Apply confidence threshold
        poses = applyConfidenceThreshold(poses, 0.3);

        // Convert coordinates back to original video space for backend
        if (poses.length > 0) {
          const pose = poses[0];
          // Transform keypoints from 192x192 space back to original video space
          pose.keypoints = pose.keypoints.map(kp => ({
            ...kp,
            x: ((kp.x - offsetX) / drawWidth) * video.videoWidth,
            y: ((kp.y - offsetY) / drawHeight) * video.videoHeight
          }));
        }

        await sendFrameToBackend(poses);
        drawOverlay(poses);

        progress.value = (video.currentTime / duration) * 100;
        requestAnimationFrame(step);
      };

      requestAnimationFrame(step);

    } else {
      // Accuracy mode with same preprocessing
      const fps = manualFps.value;
      let frameIdx = 0;

      video.pause();
      video.onseeked = async () => {
        // Same preprocessing as speed mode
        const videoAspect = video.videoWidth / video.videoHeight;
        const canvasAspect = 192 / 192;

        let drawWidth, drawHeight, offsetX, offsetY;

        if (videoAspect > canvasAspect) {
          drawWidth = 192;
          drawHeight = 192 / videoAspect;
          offsetX = 0;
          offsetY = (192 - drawHeight) / 2;
        } else {
          drawWidth = 192 * videoAspect;
          drawHeight = 192;
          offsetX = (192 - drawWidth) / 2;
          offsetY = 0;
        }

        processingCtx.fillStyle = 'black';
        processingCtx.fillRect(0, 0, 192, 192);
        processingCtx.drawImage(video, offsetX, offsetY, drawWidth, drawHeight);

        let poses = await detector.estimatePoses(processingCanvas);

        poses = applyConfidenceThreshold(poses, 0.3);

        if (poses.length > 0) {
          const pose = poses[0];
          pose.keypoints = pose.keypoints.map(kp => ({
            ...kp,
            x: ((kp.x - offsetX) / drawWidth) * video.videoWidth,
            y: ((kp.y - offsetY) / drawHeight) * video.videoHeight
          }));
        }

        await sendFrameToBackend(poses, frameIdx);
        drawOverlay(poses);

        frameIdx += stepCount.value;
        if (frameIdx / fps < duration) {
          video.currentTime = frameIdx / fps;
          progress.value = (video.currentTime / duration) * 100;
        } else {
          isProcessing.value = false;
        }
      };

      video.currentTime = 0;
    }

  } catch (err) {
    logError('Video processing failed', err);
  }
};

const sendFrameToBackend = async (poses, frameNo) => {
  if (!poses.length) return;
  const { width: w, height: h } = uploadedCanvas.value;
  const kp = poses[0].keypoints;

  const actualFrame =
    typeof frameNo === 'number'
      ? frameNo
      : uploadFrameNumber++;

  const frame = { FrameNo: actualFrame };
  kp.forEach((p,i)=>{
    const base = KEYPOINT_NAMES[i]
    frame[`${base}_x`] = p.x / w
    frame[`${base}_y`] = p.y / h
    frame[`${base}_score`] = p.score
  })

  try {
    await apiClient.post(`${SAVE_KEYPOINTS_URL}/${sessionId.value}`, frame)
  } catch (err) {
    logError('Frame upload failed', err)
  }
}

/* ───────── Calculate neck joint for each frame ───────── */
const calculateNeckJoint = (frameJoints) => {
  const getJoint = (name) => frameJoints.find(j => j.name === name)

  const head = getJoint('head')
  const leftShoulder = getJoint('left_shoulder')
  const rightShoulder = getJoint('right_shoulder')

  if (!head || !leftShoulder || !rightShoulder) return null

  // Calculate midpoint between shoulders
  const shoulderMidpoint = {
    x: (leftShoulder.x + rightShoulder.x) / 2,
    y: (leftShoulder.y + rightShoulder.y) / 2,
    z: (leftShoulder.z + rightShoulder.z) / 2
  }

  // Position neck 70% of the way from shoulders to head
  const neckRatio = 0.3
  return {
    name: 'neck',
    x: shoulderMidpoint.x + (head.x - shoulderMidpoint.x) * neckRatio,
    y: shoulderMidpoint.y + (head.y - shoulderMidpoint.y) * neckRatio,
    z: shoulderMidpoint.z + (head.z - shoulderMidpoint.z) * neckRatio
  }
}

/* ───────── Fetch & visualise 3-D skeleton ───────── */
const generateSkeleton = async () => {
  try {
    const { data } = await apiClient.get(`${GENERATE_SKELETON_URL}/${sessionId.value}`)
    if (!data?.joint_order || !Array.isArray(data.skeleton))
      throw new Error('Unexpected skeleton format')

    // Add neck to the END of joint order (to avoid messing up indices)
    jointOrder = [...data.joint_order]
    if (!jointOrder.includes('neck')) {
      jointOrder.push('neck')
    }

    // Add calculated neck joint to the END of each frame
    skeletonFrames = data.skeleton.map(frameJoints => {
      const neckJoint = calculateNeckJoint(frameJoints)
      if (neckJoint) {
        return [...frameJoints, neckJoint]
      }
      return frameJoints
    })

    // Capture form assessment if available
    if (data?.form_assessment) {
      formAssessment.value = data.form_assessment
    }

    showVideo.value = false
    showVideoPlayer.value = false
    show3D.value    = true
    await nextTick()

    initThreeJS()
  } catch (err) {
    logError('Generate skeleton failed', err)
  }
}

let skeletonGroup; // group to hold skeleton for easy transforms
let groundOffset = 0;       // y-offset to place feet on ground

const initThreeJS = () => {
  disposeThreeJS()
  if (!threeContainer.value) return

  // ── Scene & Camera ──
  scene = new THREE.Scene()

  const { clientWidth: w, clientHeight: h } = threeContainer.value
  camera = new THREE.PerspectiveCamera(55, w / h, 0.1, 1000)
  camera.position.set(0, 1.2, 10)

  // ── Renderer ──
  renderer = new THREE.WebGLRenderer({ antialias: true })
  renderer.setSize(w, h)
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1
  threeContainer.value.appendChild(renderer.domElement)

  // ── Load Gym HDRI Environment ──
  const pmremGenerator = new THREE.PMREMGenerator(renderer)
  pmremGenerator.compileEquirectangularShader()

  new RGBELoader()
    .setPath('textures/')
    .load('basement_boxing_ring_4k.hdr', (texture) => {
      const envMap = pmremGenerator.fromEquirectangular(texture).texture
      scene.background = envMap
      scene.environment = envMap
      texture.dispose()
      pmremGenerator.dispose()
    })

  // ── Lights ──
  const dirLight = new THREE.DirectionalLight(0xffffff, 1)
  dirLight.position.set(5, 10, 7)
  scene.add(dirLight)
  scene.add(new THREE.AmbientLight(0xffffff, 0.5))

  // ── Controls ──
  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true

  // ── Compute groundOffset so ankles sit at y=0 ──
  // find minimum y across all frames and ankle joints (indices 15 and 16)
  const ankleIndices = [11, 12]
  groundOffset = Infinity
  skeletonFrames.forEach(frame => {
    ankleIndices.forEach(i => {
      const y = frame[i].y
      if (y < groundOffset) groundOffset = y
    })
  })

  // ── Skeleton Group ──
  skeletonGroup = new THREE.Group()
  // lift entire group by -groundOffset
  skeletonGroup.position.set(0, groundOffset, 0)
  skeletonGroup.scale.set(4, 4, 4)
  scene.add(skeletonGroup)

  // ── Joints ──
  const jGeom = new THREE.SphereGeometry(0.03, 16, 16)
  const jMat = new THREE.MeshStandardMaterial()
  jointMeshes = jointOrder.map(() => {
    const m = new THREE.Mesh(jGeom, jMat)
    skeletonGroup.add(m)
    return m
  })

  // ── Bones ──
  // Get joint indices
  const neckIndex = jointOrder.findIndex(name => name === 'neck')
  const headIndex = jointOrder.findIndex(name => name === 'head')
  const leftShoulderIndex = jointOrder.findIndex(name => name === 'left_shoulder')
  const rightShoulderIndex = jointOrder.findIndex(name => name === 'right_shoulder')

  // Start with base connections
  allConnections = [...CONNECTIONS_3D]

  // If neck exists, remove direct shoulder-to-head connections and add proper neck connections
  if (neckIndex !== -1 && headIndex !== -1 && leftShoulderIndex !== -1 && rightShoulderIndex !== -1) {
    // Remove any direct connections between shoulders and head
    allConnections = allConnections.filter(([a, b]) => {
      const isShoulderToHead = (a === leftShoulderIndex && b === headIndex) ||
                               (a === headIndex && b === leftShoulderIndex) ||
                               (a === rightShoulderIndex && b === headIndex) ||
                               (a === headIndex && b === rightShoulderIndex)
      return !isShoulderToHead
    })

    // Add proper neck connections
    allConnections.push([headIndex, neckIndex])      // Head to neck
    allConnections.push([neckIndex, leftShoulderIndex])   // Neck to left shoulder
    allConnections.push([neckIndex, rightShoulderIndex])  // Neck to right shoulder
  }

  boneLines = allConnections.map(() => {
    const g = new THREE.BufferGeometry()
    const l = new THREE.Line(
      g,
      new THREE.LineBasicMaterial({ color: 0x000000 })
    )
    skeletonGroup.add(l)
    return l
  })

  // ── Animation Loop ──
  let frameIdx = 0
  let lastAnimTs = 0
  const FPS = 30
  const FRAME_INTERVAL = 1000 / FPS

  const animate = (ts) => {
    if (!lastAnimTs) lastAnimTs = ts
    const delta = ts - lastAnimTs
    if (delta >= FRAME_INTERVAL) {
      frameIdx = (frameIdx + 1) % skeletonFrames.length
      lastAnimTs = ts
    }

    const frame = skeletonFrames[frameIdx]
    frame.forEach(({ x, y, z }, i) => {
      // apply per-joint positions
      jointMeshes[i].position.set(x, y, z)
    })

    allConnections.forEach(([a, b], i) => {
      const pos = new Float32Array([
        jointMeshes[a].position.x, jointMeshes[a].position.y, jointMeshes[a].position.z,
        jointMeshes[b].position.x, jointMeshes[b].position.y, jointMeshes[b].position.z,
      ])
      boneLines[i].geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3))
      boneLines[i].geometry.attributes.position.needsUpdate = true
      boneLines[i].geometry.computeBoundingSphere()
    })

    controls.update()
    renderer.render(scene, camera)
    animationId = requestAnimationFrame(animate)
  }

  requestAnimationFrame(animate)
  window.addEventListener('resize', onResize)
}

const onResize = () => {
  if (!renderer) return
  const { clientWidth: w, clientHeight: h } = threeContainer.value
  camera.aspect = w / h
  camera.updateProjectionMatrix()
  renderer.setSize(w, h)
}

const disposeThreeJS = () => {
  if (animationId) cancelAnimationFrame(animationId)
  if (renderer) { renderer.dispose(); renderer.domElement?.remove() }
  window.removeEventListener('resize', onResize)
  renderer = scene = camera = controls = null
  jointMeshes = boneLines = []
  allConnections = []
  skeletonGroup = null
}


/* ───────── 2-D overlay drawing ───────── */
const drawOverlay = (poses) => {
  const canvas = uploadedCanvas.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  const v = displayVideoElement.value || uploadedVideoElement.value
  ctx.clearRect(0,0,v.videoWidth,v.videoHeight)

  poses.forEach(p=>{
    p.keypoints.forEach(k=>{
      if (k.score>=0.3){
        ctx.beginPath()
        ctx.arc(k.x,k.y,5,0,Math.PI*2)
        ctx.fillStyle='#ff0000'
        ctx.fill()
      }
    })
    drawLines2D(ctx,p)
  })
}
const drawLines2D = (ctx,pose)=>{
  ctx.lineWidth=2
  ctx.strokeStyle='rgba(0,150,255,.7)'
  CONNECTIONS_2D.forEach(([a,b])=>{
    const p1=pose.keypoints[a], p2=pose.keypoints[b]
    if(p1?.score>0.3 && p2?.score>0.3){
      ctx.beginPath()
      ctx.moveTo(p1.x,p1.y)
      ctx.lineTo(p2.x,p2.y)
      ctx.stroke()
    }
  })
}

const applyConfidenceThreshold = (poses, threshold = 0.3) => {
  return poses.map(pose => ({
    ...pose,
    keypoints: pose.keypoints.map(kp => ({
      ...kp,
      score: kp.score >= threshold ? kp.score : -10.0
    }))
  }));
};

/* ───────── Clean-up & lifecycle ───────── */
const clearUpload = () => {
  if (fileInput.value) fileInput.value.value = ''
  if (uploadedVideo.value) URL.revokeObjectURL(uploadedVideo.value)

  uploadedVideo.value = null
  isProcessing.value = false
  progress.value = 0
  errorMessage.value = null
  showVideo.value = true
  show3D.value = false
  showVideoPlayer.value = false // Reset video player visibility
  qualityAssessment.value = null
  isCheckingQuality.value = false
  formAssessment.value = null // Add this line

  // Clean up both video elements
  const hiddenVideo = uploadedVideoElement.value
  const displayVideo = displayVideoElement.value

  if (hiddenVideo) {
    hiddenVideo.pause()
    hiddenVideo.removeAttribute('src')
    hiddenVideo.load()
  }

  if (displayVideo) {
    displayVideo.pause()
    displayVideo.removeAttribute('src')
    displayVideo.load()
  }

  const c = uploadedCanvas.value
  if (c) {
    c.getContext('2d').clearRect(0, 0, c.width, c.height)
    c.width = c.height = 0
  }
  disposeThreeJS()
}

onMounted(()=>{
  resizeObserver = new ResizeObserver(()=>{
    const c=uploadedCanvas.value, v=displayVideoElement.value || uploadedVideoElement.value
    if(c&&v){ c.style.width=v.offsetWidth+'px'; c.style.height=v.offsetHeight+'px' }
  })
})
onBeforeUnmount(()=>{
  clearUpload()
  detector?.dispose()
  resizeObserver?.disconnect()
})
</script>

<style scoped>
.generate-button{margin-left:1rem; margin-top:1rem;padding:.75rem 1.5rem;background:#0071e3;color:#fff;border:none;border-radius:4px;cursor:pointer;transition:background .2s}
.generate-button:hover{background:#0063cc}
.upload-button{padding:.75rem 1.5rem;background:#0071e3;color:#fff;border:none;border-radius:4px;cursor:pointer;transition:background .2s}
.upload-button:hover{background:#0063cc}
.pose-capture-container {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 2rem;
  max-width: 1000px;
  margin: 0 auto;
}.video-upload-wrapper{display:flex;flex-direction:column;align-items:center;gap:1rem}
.video-preview{position:relative;width:100%;max-width:1280px;line-height:0}
.uploaded-video{width:100%;border-radius:8px;object-fit:contain}
.pose-overlay{position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none}

/* Updated skeleton viewer styles */
.skeleton-viewer {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 100%;
}

.three-container {
  width: 80%;
  max-width: 800px;
  height: 400px;
  margin-left: auto;
  margin-right: auto;
  border-radius: 10px;
  overflow: hidden;
  margin-top: 1rem
}

.score-overlay {
  position: relative;
  bottom: 35rem;
  left: 5rem;
  z-index: 10;
}

@media(max-width:768px){
  .three-container{height:360px}

  .skeleton-viewer {
    flex-direction: column;
  }

  .score-overlay {
    position: relative;
    top: auto;
    right: auto;
    margin-top: 1rem;
  }
}

.error-message{color:#dc3545;margin-top:1rem;padding:.5rem 1rem;background:#f8d7da;border-radius:4px;position:relative}
.close-error{position:absolute;right:.5rem;top:50%;transform:translateY(-50%);background:none;border:none;color:inherit;cursor:pointer}
.progress-bar{width:100%;max-width:500px;height:8px;background:#e0e0e0;border-radius:4px;margin:1rem auto}
.progress{height:100%;background:#0071e3;transition:width .3s}
.title-header{display:flex;align-items:center;gap:.75rem;justify-content:center;margin-bottom:1.5rem}
.title-icon{width:5%;object-fit:contain}

/* Quality check progress styles */
.quality-check-progress {
  display: flex;
  flex-direction: column;
  align-items: center;
  margin: 2rem 0;
  padding: 1.5rem;
  background: #f8f9fa;
  border-radius: 8px;
}

.quality-check-progress p {
  margin-top: 1rem;
  color: #666;
  font-size: 1rem;
}

.spinner {
  width: 40px;
  height: 40px;
  border: 4px solid #e0e0e0;
  border-top-color: #0071e3;
  border-radius: 50%;
  animation: spin 1s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

/* Rejection message styles */
.rejection-message {
  background: #fff3cd;
  border: 1px solid #ffeaa7;
  border-radius: 8px;
  padding: 1.5rem;
  margin: 1rem 0;
  text-align: center;
  color: #856404;
}

.rejection-message p {
  margin: 0.5rem 0;
}

.rejection-message p:first-child {
  font-weight: 600;
  margin-bottom: 1rem;
}
</style>
