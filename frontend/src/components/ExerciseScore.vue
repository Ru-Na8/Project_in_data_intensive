<template>
  <div class="exercise-score-card">
    <!-- Close button -->
    <button class="close-button" @click="$emit('close')" aria-label="Close feedback">
      ✕
    </button>

    <!-- Only show if we have form assessment data -->
    <div v-if="assessment" class="score-content">

      <!-- Show "BAD" classification warning -->
      <div v-if="assessment.classification === 'bad'" class="bad-classification">
        <div class="warning-icon">⚠️</div>
      </div>

      <!-- Show score for "good" classification -->
      <div v-else class="good-score">
        <div class="score-circle">
          <svg class="progress-ring" width="120" height="120">
            <circle
              class="progress-ring-background"
              stroke="#e6e6e6"
              stroke-width="8"
              fill="transparent"
              r="52"
              cx="60"
              cy="60"
            />
            <circle
              class="progress-ring-progress"
              :stroke="getScoreColor()"
              stroke-width="8"
              fill="transparent"
              r="52"
              cx="60"
              cy="60"
              :stroke-dasharray="circumference"
              :stroke-dashoffset="strokeDashoffset"
              stroke-linecap="round"
            />
          </svg>
          <div class="score-text">
            <div class="score-number">{{ roundedScore }}</div>
            <div class="score-label">/ 5</div>
          </div>
        </div>


      </div>

      <!-- Feedback Section (shown for both good and bad) -->
      <div v-if="hasFeedback" class="feedback-section">
        <div class="feedback-header">
          <h4>{{ feedbackSummary.overall_assessment }}</h4>
          <p class="feedback-priority">{{ feedbackSummary.priority_message }}</p>
        </div>

        <!-- Critical Issues -->
        <div v-if="criticalIssues.length > 0" class="feedback-issues critical">
          <div class="issue-header">
            <span class="issue-title">Fix First</span>
          </div>
          <ul class="issue-list">
            <li v-for="issue in criticalIssues" :key="issue.category" class="issue-item">
              {{ issue.message }}
            </li>
          </ul>
        </div>

        <!-- Warning Issues -->
        <div v-if="warningIssues.length > 0 && criticalIssues.length === 0" class="feedback-issues warning">
          <div class="issue-header">
            <span class="issue-title">Improve</span>
          </div>
          <ul class="issue-list">
            <li v-for="issue in warningIssues" :key="issue.category" class="issue-item">
              {{ issue.message }}
            </li>
          </ul>
        </div>

        <!-- Perfect form message - now considers both score and issues -->
        <div v-if="isPerfectForm" class="feedback-perfect">
          <span>Perfect form!</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  assessment: {
    type: Object,
    default: null
  }
})

const emit = defineEmits(['close'])

// Check if we have feedback data
const hasFeedback = computed(() => {
  return props.assessment?.detailed_feedback?.feedback_by_severity
})

const feedbackSummary = computed(() => {
  return props.assessment?.detailed_feedback || {}
})

const criticalIssues = computed(() => {
  return feedbackSummary.value?.feedback_by_severity?.critical || []
})

const warningIssues = computed(() => {
  return feedbackSummary.value?.feedback_by_severity?.warning || []
})

// Round score to whole number (0-5)
const roundedScore = computed(() => {
  if (!props.assessment?.performance_score) return '0'
  return Math.round(props.assessment.performance_score).toString()
})

// Check if form is truly perfect - considers both score and issues
const isPerfectForm = computed(() => {
  const hasNoIssues = criticalIssues.value.length === 0 && warningIssues.value.length === 0
  const hasGoodScore = props.assessment?.performance_score >= 4.5 // Score must be 4.5+ out of 5
  const isNotBadClassification = props.assessment?.classification !== 'bad'

  return hasNoIssues && hasGoodScore && isNotBadClassification
})

// Console log the score instead of showing it
const logScore = () => {
  if (props.assessment?.performance_score !== undefined) {
    console.log('Exercise Assessment:', {
      score: props.assessment.performance_score.toFixed(1),
      framesAnalyzed: props.assessment.frames_analyzed,
      classification: props.assessment.classification
    })
  }
}

// Convert score to percentage for progress ring (0 = 100%, 5 = 0%)
const scorePercentage = computed(() => {
  if (!props.assessment?.performance_score) return 100
  const score = props.assessment.performance_score

  // Log the score when computed
  logScore()

  return Math.max(0, Math.min(100, ((5 - score) / 5) * 100))
})

// Circle math for progress ring
const circumference = 2 * Math.PI * 52

const strokeDashoffset = computed(() => {
  return circumference - (scorePercentage.value / 100) * circumference
})

// Get color based on score
const getScoreColor = () => {
  const percentage = scorePercentage.value
  if (percentage >= 80) return '#10b981' // Green for excellent (0-1)
  if (percentage >= 60) return '#3b82f6' // Blue for good (1-2)
  if (percentage >= 40) return '#f59e0b' // Orange for fair (2-3)
  return '#ef4444' // Red for poor (3-5)
}


</script>

<style scoped>
.exercise-score-card {
  background: white;
  border-radius: 12px;
  padding: 1.5rem;
  box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
  border: 1px solid #e5e7eb;
  max-width: 380px;
  margin: 1rem 0 1rem auto;
  margin-right: 2rem;
  position: relative;
}

.close-button {
  position: absolute;
  top: 0.75rem;
  right: 0.75rem;
  background: none;
  border: none;
  font-size: 1.25rem;
  color: #9ca3af;
  cursor: pointer;
  padding: 0.25rem;
  line-height: 1;
  border-radius: 4px;
  transition: all 0.2s ease;
  z-index: 10;
}

.close-button:hover {
  color: #6b7280;
  background: #f3f4f6;
}

.close-button:focus {
  outline: 2px solid #3b82f6;
  outline-offset: 2px;
}

.score-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 1.5rem;
}

/* Good score styles */
.good-score {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1rem;
}

.score-circle {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
}

.progress-ring {
  transform: rotate(-90deg);
}

.progress-ring-progress {
  transition: stroke-dashoffset 0.8s ease-in-out;
}

.score-text {
  position: absolute;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}

.score-number {
  font-size: 2rem;
  font-weight: 700;
  color: #1f2937;
  line-height: 1;
}

.score-label {
  font-size: 0.875rem;
  color: #6b7280;
  font-weight: 500;
  margin-top: 0.25rem;
}

.score-details h3 {
  font-size: 1.25rem;
  font-weight: 600;
  color: #1f2937;
  margin: 0;
}

/* Bad classification styles */
.bad-classification {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.75rem;
  padding: 1rem;
  background: #fef2f2;
  border-radius: 8px;
  border: 1px solid #fecaca;
}

.warning-icon {
  font-size: 2.5rem;
}

.bad-classification h3 {
  font-size: 1.25rem;
  font-weight: 600;
  color: #dc2626;
  margin: 0;
}

/* Feedback Section */
.feedback-section {
  width: 100%;
  border-top: 1px solid #e5e7eb;
  padding-top: 1rem;
}

.feedback-header h4 {
  font-size: 1rem;
  font-weight: 600;
  color: #1f2937;
  margin: 0 0 0.25rem 0;
}

.feedback-priority {
  font-size: 0.875rem;
  color: #6b7280;
  margin: 0 0 1rem 0;
}

.feedback-issues {
  margin-bottom: 1rem;
}

.issue-header {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.5rem;
}

.issue-title {
  font-size: 0.875rem;
  font-weight: 600;
  color: #dc2626;
}

.feedback-issues.warning .issue-title {
  color: #d97706;
}

.issue-list {
  list-style: none;
  padding: 0;
  margin: 0;
  max-height: 150px;
  overflow-y: auto;
  scrollbar-width: thin;
  scrollbar-color: #d1d5db #f9fafb;
}

.issue-list::-webkit-scrollbar {
  width: 6px;
}

.issue-list::-webkit-scrollbar-track {
  background: #f9fafb;
  border-radius: 3px;
}

.issue-list::-webkit-scrollbar-thumb {
  background: #d1d5db;
  border-radius: 3px;
}

.issue-list::-webkit-scrollbar-thumb:hover {
  background: #9ca3af;
}

.issue-item {
  font-size: 0.875rem;
  color: #4b5563;
  padding: 0.5rem 0;
  padding-left: 1.5rem;
  position: relative;
  line-height: 1.4;
  text-align: left;
}

.issue-item::before {
  content: '•';
  position: absolute;
  left: 0.5rem;
  color: #9ca3af;
}

.feedback-perfect {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  padding: 0.75rem;
  background: #f0fdf4;
  border-radius: 6px;
  border: 1px solid #bbf7d0;
}

.feedback-perfect span {
  font-size: 0.875rem;
  font-weight: 500;
  color: #166534;
}

/* Responsive adjustments */
@media (max-width: 768px) {
  .exercise-score-card {
    max-width: 340px;
    padding: 1rem;
    margin-right: 1rem;
  }

  .close-button {
    top: 0.5rem;
    right: 0.5rem;
    font-size: 1.125rem;
  }

  .score-circle svg {
    width: 100px;
    height: 100px;
  }

  .score-number {
    font-size: 1.5rem;
  }
}
</style>
