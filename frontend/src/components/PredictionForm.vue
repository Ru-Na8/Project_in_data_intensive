<template>
  <div class="container">
    <section :id="sectionId">
      <div class="title-row">
          <h2>{{ title }}</h2>
          <img :src="iconSrc" :alt="iconAlt" class="icon" />
      </div>

      <form @submit.prevent="submitFile" class="prediction-form">
        <div class="file-input">
          <label for="csv-input">Upload CSV File:</label>
          <input type="file" @change="handleFileUpload" id="csv-input" accept=".csv" required />
        </div>
        <button type="submit" :disabled="!selectedFile">Predict</button>
      </form>

      <div class="result" v-if="predictions.length || errorMessage">
        <h3>Prediction(s)</h3>
        <div class="predictions-list">
          <div v-for="(prediction, index) in predictions" :key="index">
            Prediction {{ index + 1 }}: {{ prediction }}
          </div>
        </div>
        <div id="error-message" v-if="errorMessage">
          <div class="error-title">{{ errorTitle }}</div>
          <div class="error-details" v-if="errorDetails.length">
            <div v-for="(detail, index) in formattedDetails" :key="index" class="error-detail-line">
              {{ detail }}
            </div>
          </div>
          <div class="error-instruction" v-if="showFeatureError">
            Please ensure your CSV file contains the correct features used during model training.
          </div>
          <div v-if="isNetworkError" class="error-instruction">
            Check your internet connection and try again.
          </div>
        </div>
      </div>
    </section>
  </div>
</template>

<script>
import apiClient from '../services/apiClient.js'

export default {
  props: {
    title: String,
    iconSrc: String,
    iconAlt: String,
    endpoint: String,
    sectionId: String,
  },
  data() {
    return {
      selectedFile: null,
      predictions: [],
      errorMessage: '',
      errorTitle: '',
      errorDetails: [],
      showFeatureError: false,
      isNetworkError: false,
    }
  },
  computed: {
    formattedDetails() {
      return this.errorDetails.filter((line) => line.trim().length > 0)
    },
  },
  methods: {
    handleFileUpload(event) {
      this.selectedFile = event.target.files[0]
      this.resetErrorState()
      this.predictions = []
    },
    resetErrorState() {
      this.errorMessage = ''
      this.errorTitle = ''
      this.errorDetails = []
      this.showFeatureError = false
      this.isNetworkError = false
    },
    async submitFile() {
      try {
        this.resetErrorState()

        if (!this.selectedFile) {
          this.errorMessage = 'Please select a CSV file.'
          return
        }

        const formData = new FormData()
        formData.append('file', this.selectedFile)

        const response = await apiClient.post(this.endpoint, formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
        })

        this.predictions = response.data.predictions
      } catch (error) {
        this.handleApiError(error)
      }
    },
    handleApiError(error) {
      if (error.networkError) {
        this.isNetworkError = true
        this.errorTitle = 'Network Error'
        this.errorMessage = 'Could not connect to the server'
      } else if (error.serverError) {
        this.errorTitle = error.message || 'Server Error'
        this.errorMessage = 'Validation failed'
        this.errorDetails = this.normalizeErrorDetails(error.details)
        this.showFeatureError = error.validationError
      } else {
        this.errorTitle = 'Application Error'
        this.errorMessage = error.message || 'An unknown error occurred'
      }
    },
    normalizeErrorDetails(details) {
      if (Array.isArray(details)) {
        return details
      }
      if (typeof details === 'string') {
        return details.split('\n')
      }
      return [String(details)]
    },
  },
}
</script>

<style scoped>
.container {
  max-width: 800px;
  margin: 0 auto;
  margin-top: 100px;
  background-color: #f5f5f7;
  border-radius: 18px;
  box-shadow: 8px 8px 16px 0 rgba(0, 0, 0, 0.08);
  padding: 30px;
}

h2 {
  font-size: 28px;
  font-weight: 700;
  margin-bottom: 20px;
  color: #1d1d1f;
}

.file-input {
  margin-bottom: 20px;
}

.icon {
  width: 5%;
  height: auto;
  margin-right: 8px;
}

.title-row {
  display: flex;
  justify-content: center;
  align-items: center;
  gap: 12px;
  margin-bottom: 20px;
}

.title-row h2 {
  margin: 0;
}

label {
  font-size: 16px;
  font-weight: 500;
  color: #1d1d1f;
  display: block;
  margin-bottom: 10px;
}

input[type='file'] {
  width: 100%;
  padding: 12px;
  border: 1px solid #d2d2d7;
  border-radius: 12px;
  font-size: 16px;
  margin-bottom: 20px;
  background-color: #fafafc;
}

button {
  background-color: #0071e3;
  color: #ffffff;
  border: none;
  padding: 12px 24px;
  border-radius: 12px;
  font-size: 16px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.3s ease;
}

button:hover:not(:disabled) {
  background-color: #0063cc;
}

button:disabled {
  background-color: #999;
  cursor: not-allowed;
}

.result {
  margin-top: 30px;
  padding: 20px;
  background-color: #fafafc;
  border-radius: 12px;
  border: 1px solid #d2d2d7;
}

.result h3 {
  font-size: 20px;
  font-weight: 600;
  color: #1d1d1f;
  margin-bottom: 10px;
}

.predictions-list {
  font-size: 16px;
  color: #1d1d1f;
  margin-bottom: 20px;
}

.predictions-list > div {
  margin-bottom: 8px;
}

#error-message {
  color: #ff3b30;
  font-size: 16px;
  margin-top: 10px;
  padding: 15px;
  background-color: #fff0f0;
  border-radius: 8px;
  border: 1px solid #ffd6d6;
}

.error-title {
  font-weight: 600;
  margin-bottom: 8px;
}

.error-detail-line {
  font-family: monospace;
  font-size: 14px;
  margin: 4px 0;
  padding-left: 10px;
  border-left: 3px solid #ff8080;
}

.error-instruction {
  margin-top: 12px;
  color: #666;
  font-style: italic;
}
</style>
