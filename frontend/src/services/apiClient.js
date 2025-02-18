import axios from 'axios'
import config from '../config.js'

const apiClient = axios.create({
  baseURL: config.VUE_APP_API_URL,
})

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const normalizedError = {
      original: error,
      networkError: !error.response,
      serverError: !!error.response,
      message: '',
      details: [],
      validationError: false,
      code: null,
    }

    if (error.response) {
      const { detail, message } = error.response.data

      if (typeof detail === 'string') {
        normalizedError.message = detail
      } else if (typeof detail === 'object') {
        normalizedError.message = detail.message || 'Validation Error'
        normalizedError.details = detail.details || []
        normalizedError.code = detail.code || error.response.status
        normalizedError.validationError = detail.type === 'FEATURE_VALIDATION_ERROR'
      } else {
        normalizedError.message = message || `Server Error (${error.response.status})`
      }

      normalizedError.code = error.response.status
    } else if (error.request) {
      normalizedError.message = 'Network Error: Could not reach the server'
      normalizedError.code = 'NETWORK_ERROR'
    } else {
      normalizedError.message = error.message || 'Unknown Application Error'
      normalizedError.code = 'UNKNOWN_ERROR'
    }

    console.error('API Error:', normalizedError)
    return Promise.reject(normalizedError)
  },
)

export default apiClient
