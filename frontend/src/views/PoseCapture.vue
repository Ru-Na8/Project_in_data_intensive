<template>
  <div class="pose-capture-container">
    <!-- ── Header ── -->
    <div class="title-header">
      <h1>Pose Capture</h1>
      <img src="/video-upload.png" alt="video icon" class="title-icon" />
    </div>

    <!-- ── Upload & preview ── -->
    <div class="video-upload-wrapper">
      <input type="file" accept="video/*" hidden ref="fileInput" @change="handleVideoUpload" />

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

      <div v-if="uploadedVideo && showVideo" class="video-preview">
        <video ref="uploadedVideoElement" controls class="uploaded-video" />
        <canvas ref="uploadedCanvas" class="pose-overlay" />
      </div>
    </div>

    <!-- ── 3-D viewer ── -->
    <div v-if="show3D" ref="threeContainer" class="three-container"></div>

    <!-- ── Controls ── -->
    <div class="controls">
      <button
          class="generate-button"
          v-if="uploadedVideo && showVideo"
          :disabled="isProcessing"
          @click="processUploadedVideo"
        >
          {{ isProcessing ? 'Processing…' : 'Analyze Video' }}
      </button>

      <button
        v-if="sessionId && !isProcessing && showVideo"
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
import apiClient from '../services/apiClient.js'

/* ───────── Back-end endpoints ───────── */
const SAVE_KEYPOINTS_URL = '/api/v1/pose/save-keypoints'
const GENERATE_SKELETON_URL = '/api/v1/pose/generate-skeleton'

/* ───────── Reactives & refs ───────── */
const uploadedVideo        = ref(null)
const uploadedVideoElement = ref(null)
const uploadedCanvas       = ref(null)
const fileInput            = ref(null)
const threeContainer       = ref(null)

const isProcessing = ref(false)
const progress     = ref(0)
const errorMessage = ref(null)
const sessionId    = ref(null)

const showVideo = ref(true)
const show3D    = ref(false)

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

/* ───────── Helpers ───────── */
const logError = (msg, err) => {
  console.error(msg, err)
  errorMessage.value = `${msg}: ${err.message}`
  isProcessing.value = false
  setTimeout(() => (errorMessage.value = null), 5000)
}

const initializeDetector = async () => {
  if (!detector) {
    await tf.ready()
    detector = await poseDetection.createDetector(
      poseDetection.SupportedModels.MoveNet,
      { modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
    )
  }
}

const openFileDialog = () => {
  if (fileInput.value) fileInput.value.value = ''
  fileInput.value.click()
}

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

  showVideo.value = true
  show3D.value    = false
  disposeThreeJS()

  uploadedVideo.value = URL.createObjectURL(file)
  await nextTick()

  const video  = uploadedVideoElement.value
  const canvas = uploadedCanvas.value
  video.src    = uploadedVideo.value

  await new Promise((res, rej) => {
    video.onloadedmetadata = () => {
      canvas.width  = video.videoWidth
      canvas.height = video.videoHeight
      resizeObserver.observe(video)
      res()
    }
    video.onerror = rej
  })
}


const processUploadedVideo = async () => {
  if (!uploadedVideo.value) return
  isProcessing.value = true
  progress.value = 0
  uploadFrameNumber = 0

  try {
    await initializeDetector()
    const video = uploadedVideoElement.value
    video.currentTime = 0

    let last = 0
    const step = async (ts) => {
      if (!isProcessing.value || video.ended) { isProcessing.value = false; return }
      if (ts - last >= 1000/30) {
        const poses = await detector.estimatePoses(video)
        await sendFrameToBackend(poses)
        drawOverlay(poses)
        last = ts
        progress.value = (video.currentTime / video.duration)*100
      }
      requestAnimationFrame(step)
    }

    await video.play()
    requestAnimationFrame(step)
  } catch (err) {
    logError('Video processing failed', err)
  }
}

const sendFrameToBackend = async (poses) => {
  if (!poses.length) return
  const { width:w, height:h } = uploadedCanvas.value
  const kp = poses[0].keypoints

  const frame = { FrameNo: uploadFrameNumber++ }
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

/* ───────── Fetch & visualise 3-D skeleton ───────── */
const generateSkeleton = async () => {
  try {
    const { data } = await apiClient.get(`${GENERATE_SKELETON_URL}/${sessionId.value}`)
    const payload = data?.skeleton
    if (!payload?.joint_order || !Array.isArray(payload.skeleton))
      throw new Error('Unexpected skeleton format')

    jointOrder     = payload.joint_order
    skeletonFrames = payload.skeleton

    showVideo.value = false
    show3D.value    = true
    await nextTick()

    initThreeJS()
  } catch (err) {
    logError('Generate skeleton failed', err)
  }
}

/* ─────────  Three-JS viewer  ───────── */
const initThreeJS = () => {
  disposeThreeJS()
  if (!threeContainer.value) return

  scene = new THREE.Scene()
  scene.background = new THREE.Color('#ffffff')

  const { clientWidth:w, clientHeight:h } = threeContainer.value
  camera = new THREE.PerspectiveCamera(45, w/h, 0.1, 1000)
  camera.position.set(0,1.2,3)

  renderer = new THREE.WebGLRenderer({ antialias:true })
  renderer.setSize(w,h)
  threeContainer.value.appendChild(renderer.domElement)

  const dirLight = new THREE.DirectionalLight(0xffffff, 1)
  dirLight.position.set(5, 10, 7)
  scene.add(dirLight)

  scene.add(new THREE.AmbientLight(0xffffff, 0.5))

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true

  /* joints */
  const jGeom = new THREE.SphereGeometry(0.03,16,16)
  const jMat  = new THREE.MeshStandardMaterial()
  jointMeshes = jointOrder.map(()=>{ const m=new THREE.Mesh(jGeom,jMat); scene.add(m); return m })

  /* bones */
  boneLines = CONNECTIONS_3D.map(()=>{
    const g=new THREE.BufferGeometry()
    const l = new THREE.Line(
      g,
      new THREE.LineBasicMaterial({ color: 0x000000 })
    )
    scene.add(l)
    return l
  })

  let frameIdx = 0
let lastAnimTs = 0
const FPS = 30
const FRAME_INTERVAL = 1000 / FPS

const animate = (ts) => {
  // only advance frame every FRAME_INTERVAL ms
  if (!lastAnimTs) lastAnimTs = ts
  const delta = ts - lastAnimTs
  if (delta >= FRAME_INTERVAL) {
    // ── advance to next skeleton frame ──
    frameIdx = (frameIdx + 1) % skeletonFrames.length
    lastAnimTs = ts
  }

  // ── apply positions of current frameIdx ──
  const frame = skeletonFrames[frameIdx]
  frame.forEach(({ x, y, z }, i) => {
    jointMeshes[i].position.set(x, y, z)
  })
  CONNECTIONS_3D.forEach(([a, b], i) => {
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
  const { clientWidth:w, clientHeight:h } = threeContainer.value
  camera.aspect = w/h
  camera.updateProjectionMatrix()
  renderer.setSize(w,h)
}

const disposeThreeJS = () => {
  if (animationId) cancelAnimationFrame(animationId)
  if (renderer) { renderer.dispose(); renderer.domElement?.remove() }
  window.removeEventListener('resize', onResize)
  renderer = scene = camera = controls = null
  jointMeshes = boneLines = []
}

/* ───────── 2-D overlay drawing ───────── */
const drawOverlay = (poses) => {
  const canvas = uploadedCanvas.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  const v = uploadedVideoElement.value
  ctx.clearRect(0,0,v.videoWidth,v.videoHeight)

  poses.forEach(p=>{
    p.keypoints.forEach(k=>{
      if (k.score>0.3){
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

/* ───────── Clean-up & lifecycle ───────── */
const clearUpload = () => {
  if (fileInput.value) fileInput.value.value=''
  if (uploadedVideo.value) URL.revokeObjectURL(uploadedVideo.value)

  uploadedVideo.value=null
  isProcessing.value=false
  progress.value=0
  errorMessage.value=null
  showVideo.value=true
  show3D.value=false

  uploadedVideoElement.value?.pause()
  uploadedVideoElement.value?.removeAttribute('src')
  uploadedVideoElement.value?.load()

  const c=uploadedCanvas.value
  if (c){ c.getContext('2d').clearRect(0,0,c.width,c.height); c.width=c.height=0 }
  disposeThreeJS()
}

onMounted(()=>{
  resizeObserver = new ResizeObserver(()=>{
    const c=uploadedCanvas.value, v=uploadedVideoElement.value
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
.three-container {
  width: 80%;
  max-width: 800px;
  height: 400px;
  margin-left: auto;
  margin-right: auto;
  border-radius: 10px;
  overflow: hidden;
  margin-top: 1rem
}@media(max-width:768px){.three-container{height:360px}}
.error-message{color:#dc3545;margin-top:1rem;padding:.5rem 1rem;background:#f8d7da;border-radius:4px;position:relative}
.close-error{position:absolute;right:.5rem;top:50%;transform:translateY(-50%);background:none;border:none;color:inherit;cursor:pointer}
.progress-bar{width:100%;max-width:500px;height:8px;background:#e0e0e0;border-radius:4px;margin:1rem auto}
.progress{height:100%;background:#0071e3;transition:width .3s}
.title-header{display:flex;align-items:center;gap:.75rem;justify-content:center;margin-bottom:1.5rem}
.title-icon{width:5%;object-fit:contain}
</style>
