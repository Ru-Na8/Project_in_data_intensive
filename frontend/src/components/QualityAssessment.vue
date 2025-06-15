<template>
  <Teleport to="body">
    <Transition name="toast" appear>
      <div v-if="visible" class="toast-overlay">
        <div class="toast-container">
          <div
            class="quality-toast"
            :class="assessmentClass"
          >
            <!-- Close button -->
            <button
              class="close-button"
              @click="closeToast"
              aria-label="Close notification"
            >
              <svg viewBox="0 0 24 24" fill="currentColor">
                <path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/>
              </svg>
            </button>

            <!-- Progress bar -->
            <div class="progress-bar">
              <div class="progress-fill" :style="{ animationDuration: '5s' }"></div>
            </div>

            <div class="toast-content">
              <div class="toast-header">
                <div class="quality-icon">
                  <svg v-if="assessment.category === 'reject'" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"/>
                  </svg>
                  <svg v-else-if="assessment.category === 'warning'" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z"/>
                  </svg>
                  <svg v-else viewBox="0 0 24 24" fill="currentColor">
                    <path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/>
                  </svg>
                </div>
                <div class="toast-title-section">
                  <h3 class="quality-title">{{ title }}</h3>
                  <p class="quality-message">{{ message }}</p>
                </div>
              </div>

              <div v-if="assessment.category === 'warning'" class="quality-tips">
                <p class="tips-title">💡 Tips to improve quality:</p>
                <div class="tips-grid">
                  <span class="tip-item">Good lighting</span>
                  <span class="tip-item">Full body in frame</span>
                  <span class="tip-item">Minimal movement</span>
                  <span class="tip-item">Stable camera</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'

const props = defineProps({
  assessment: {
    type: Object,
    required: true,
    validator: (value) => {
      return value &&
        typeof value.qualityScore === 'number' &&
        typeof value.avgPoseConfidence === 'number' &&
        ['reject', 'warning', 'accept'].includes(value.category)
    }
  },
  visible: {
    type: Boolean,
    default: true
  }
})

const emit = defineEmits(['hide'])

const internalVisible = ref(true)

// Auto-hide after 5 seconds
onMounted(() => {
  // Console log the quality metrics instead of showing them to user
  console.log('Quality Assessment:', {
    qualityScore: props.assessment.qualityScore.toFixed(2),
    poseConfidence: `${(props.assessment.avgPoseConfidence * 100).toFixed(1)}%`,
    category: props.assessment.category
  })

  setTimeout(() => {
    closeToast()
  }, 5000)
})

const closeToast = () => {
  internalVisible.value = false
  emit('hide')
}

const visible = computed(() => props.visible && internalVisible.value)

const assessmentClass = computed(() => ({
  'quality-reject': props.assessment.category === 'reject',
  'quality-warning': props.assessment.category === 'warning',
  'quality-accept': props.assessment.category === 'accept'
}))

const title = computed(() => {
  switch (props.assessment.category) {
    case 'reject':
      return 'Poor Video Quality'
    case 'warning':
      return 'Moderate Video Quality'
    case 'accept':
      return 'Good Video Quality'
    default:
      return ''
  }
})

const message = computed(() => {
  switch (props.assessment.category) {
    case 'reject':
      return 'Video quality is too low for accurate pose analysis'
    case 'warning':
      return 'Video quality is acceptable but not optimal'
    case 'accept':
      return 'Video quality is excellent for pose analysis'
    default:
      return ''
  }
})
</script>

<style scoped>
.toast-overlay {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  z-index: 9999;
  pointer-events: none;
}

.toast-container {
  display: flex;
  justify-content: center;
  padding: 1rem;
  pointer-events: none;
}

.quality-toast {
  background: white;
  border-radius: 16px;
  box-shadow:
    0 20px 25px -5px rgba(0, 0, 0, 0.1),
    0 10px 10px -5px rgba(0, 0, 0, 0.04),
    0 0 0 1px rgba(0, 0, 0, 0.05);
  max-width: 480px;
  width: 100%;
  position: relative;
  overflow: hidden;
  pointer-events: auto;
  backdrop-filter: blur(12px);
  border: 2px solid;
}

.quality-reject {
  border-color: #ef4444;
  background: linear-gradient(135deg, #fef2f2 0%, #fff5f5 100%);
}

.quality-warning {
  border-color: #f59e0b;
  background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
}

.quality-accept {
  border-color: #10b981;
  background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
}

.close-button {
  position: absolute;
  top: 12px;
  right: 12px;
  width: 32px;
  height: 32px;
  border: none;
  background: rgba(0, 0, 0, 0.1);
  border-radius: 50%;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.2s ease;
  z-index: 10;
}

.close-button:hover {
  background: rgba(0, 0, 0, 0.2);
  transform: scale(1.1);
}

.close-button svg {
  width: 16px;
  height: 16px;
  color: #6b7280;
}

.progress-bar {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 3px;
  background: rgba(0, 0, 0, 0.1);
  overflow: hidden;
}

.progress-fill {
  height: 100%;
  width: 100%;
  transform: translateX(-100%);
  animation: progress linear forwards;
}

.quality-reject .progress-fill {
  background: linear-gradient(90deg, #ef4444, #dc2626);
}

.quality-warning .progress-fill {
  background: linear-gradient(90deg, #f59e0b, #d97706);
}

.quality-accept .progress-fill {
  background: linear-gradient(90deg, #10b981, #059669);
}

@keyframes progress {
  to {
    transform: translateX(0);
  }
}

.toast-content {
  padding: 1.5rem;
  padding-top: 2rem;
}

.toast-header {
  display: flex;
  align-items: flex-start;
  gap: 1rem;
  margin-bottom: 1.5rem;
}

.quality-icon {
  width: 48px;
  height: 48px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.quality-reject .quality-icon {
  background: rgba(239, 68, 68, 0.15);
  color: #dc2626;
}

.quality-warning .quality-icon {
  background: rgba(245, 158, 11, 0.15);
  color: #d97706;
}

.quality-accept .quality-icon {
  background: rgba(16, 185, 129, 0.15);
  color: #059669;
}

.quality-icon svg {
  width: 24px;
  height: 24px;
}

.toast-title-section {
  flex: 1;
  min-width: 0;
}

.quality-title {
  font-size: 1.25rem;
  font-weight: 700;
  margin: 0 0 0.5rem;
  letter-spacing: -0.025em;
}

.quality-reject .quality-title {
  color: #dc2626;
}

.quality-warning .quality-title {
  color: #d97706;
}

.quality-accept .quality-title {
  color: #059669;
}

.quality-message {
  color: #6b7280;
  margin: 0;
  font-size: 0.95rem;
  line-height: 1.5;
}

.quality-tips {
  background: rgba(245, 158, 11, 0.08);
  border: 1px solid rgba(245, 158, 11, 0.2);
  padding: 1rem;
  border-radius: 12px;
}

.tips-title {
  margin: 0 0 0.75rem;
  color: #92400e;
  font-weight: 600;
  font-size: 0.9rem;
}

.tips-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.5rem;
}

.tip-item {
  background: rgba(255, 255, 255, 0.7);
  padding: 0.5rem 0.75rem;
  border-radius: 8px;
  font-size: 0.85rem;
  color: #78716c;
  font-weight: 500;
  text-align: center;
  border: 1px solid rgba(245, 158, 11, 0.1);
}

/* Toast Animation */
.toast-enter-active,
.toast-leave-active {
  transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
}

.toast-enter-from {
  opacity: 0;
  transform: translateY(-100px) scale(0.9);
}

.toast-leave-to {
  opacity: 0;
  transform: translateY(-50px) scale(0.95);
}

/* Mobile Responsive */
@media (max-width: 640px) {
  .toast-container {
    padding: 0.5rem;
  }

  .toast-content {
    padding: 1rem;
    padding-top: 1.5rem;
  }

  .toast-header {
    flex-direction: column;
    text-align: center;
    gap: 0.75rem;
  }

  .tips-grid {
    grid-template-columns: 1fr;
  }
}
</style>
