import { describe, it, expect, vi, beforeAll, afterEach } from 'vitest'
import MockAdapter from 'axios-mock-adapter'
import apiClient from '../../services/apiClient.js'

vi.mock('../../config.js', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    VUE_APP_API_URL: 'http://localhost:5000',
  }
})

describe('apiClient', () => {
  let mock

  beforeAll(() => {
    mock = new MockAdapter(apiClient)
  })

  afterEach(() => {
    mock.reset()
  })

  describe('Error Handling', () => {
    it('should_handle_network_errors', async () => {
      mock.onGet('/test').reply(() => {
        const error = new Error('Network Error')
        error.request = {}
        return Promise.reject(error)
      })

      await expect(apiClient.get('/test')).rejects.toMatchObject({
        networkError: true,
        message: 'Network Error: Could not reach the server',
        code: 'NETWORK_ERROR',
      })
    })

    it('should_handle_server_errors_with_string_detail', async () => {
      mock.onGet('/test').reply(400, {
        detail: 'Invalid input format',
      })

      await expect(apiClient.get('/test')).rejects.toMatchObject({
        serverError: true,
        message: 'Invalid input format',
        code: 400,
        details: [],
      })
    })

    it('should_handle_server_errors_with_object_detail', async () => {
      mock.onGet('/test').reply(422, {
        detail: {
          message: 'Validation failed',
          details: ['Field required'],
          code: 422,
          type: 'FEATURE_VALIDATION_ERROR',
        },
      })

      await expect(apiClient.get('/test')).rejects.toMatchObject({
        serverError: true,
        message: 'Validation failed',
        details: ['Field required'],
        code: 422,
        validationError: true,
      })
    })

    it('should_handle_server_errors_without_detail', async () => {
      mock.onGet('/test').reply(500, {
        message: 'Internal server error',
      })

      await expect(apiClient.get('/test')).rejects.toMatchObject({
        serverError: true,
        message: 'Internal server error',
        code: 500,
      })
    })

    it('should_handle_generic_errors', async () => {
      const error = new Error('Custom client error')
      mock.onGet('/test').reply(() => Promise.reject(error))

      await expect(apiClient.get('/test')).rejects.toMatchObject({
        message: 'Custom client error',
        code: 'UNKNOWN_ERROR',
      })
    })
  })
})
