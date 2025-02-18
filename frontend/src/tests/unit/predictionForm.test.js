import { describe, it, expect, beforeEach, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import PredictionForm from '../../components/PredictionForm.vue'
import apiClient from '../../services/apiClient.js'

vi.mock('../../services/apiClient.js')

describe('CSV Prediction Component', () => {
  let wrapper
  const mockFile = new File(['content'], 'test.csv', { type: 'text/csv' })

  const mockProps = {
    title: 'Test Model',
    iconSrc: 'icon.png',
    iconAlt: 'Test Icon',
    endpoint: '/test-endpoint',
    sectionId: 'test-section',
  }

  beforeEach(() => {
    wrapper = mount(PredictionForm, { props: mockProps })
    vi.clearAllMocks()
  })

  describe('Initial Rendering', () => {
    it('should_display_correct_title_and_icon_when_provided_with_props', () => {
      expect(wrapper.find('h2').text()).toBe(mockProps.title)
      expect(wrapper.find('img').attributes('src')).toBe(mockProps.iconSrc)
      expect(wrapper.find('img').attributes('alt')).toBe(mockProps.iconAlt)
    })

    it('should_have_disabled_submit_button_when_no_file_selected', () => {
      expect(wrapper.find('button').attributes('disabled')).toBeDefined()
    })
  })

  describe('File Handling', () => {
    it('should_update_selectedFile_and_clear_errors_when_file_uploaded', async () => {
      const file = new File(['content'], 'test.csv', { type: 'text/csv' })
      const fileList = {
        0: file,
        length: 1,
        item: (index) => (index === 0 ? file : null),
      }

      Object.defineProperty(wrapper.find('input[type="file"]').element, 'files', {
        get: () => fileList,
      })

      await wrapper.find('input[type="file"]').trigger('change')

      expect(wrapper.vm.selectedFile).toEqual(file)
      expect(wrapper.vm.errorMessage).toBe('')
    })
  })

  describe('Form Submission', () => {
    it('should_call_api_with_correct_parameters_when_valid_file_submitted', async () => {
      const formData = new FormData()
      formData.append('file', mockFile)

      wrapper.vm.selectedFile = mockFile
      await wrapper.vm.submitFile()

      expect(apiClient.post).toHaveBeenCalledWith(
        mockProps.endpoint,
        formData,
        expect.objectContaining({
          headers: { 'Content-Type': 'multipart/form-data' },
        }),
      )
    })

    it('should_show_error_message_when_submitting_without_file', async () => {
      await wrapper.vm.submitFile()
      expect(wrapper.vm.errorMessage).toBe('Please select a CSV file.')
    })
  })

  describe('API Responses', () => {
    it('should_display_predictions_when_api_call_succeeds', async () => {
      const mockPredictions = [1, 0, 1]
      apiClient.post.mockResolvedValue({ data: { predictions: mockPredictions } })

      wrapper.vm.selectedFile = mockFile
      await wrapper.vm.submitFile()

      expect(wrapper.vm.predictions).toEqual(mockPredictions)
      expect(wrapper.find('.predictions-list').exists()).toBe(true)
    })
  })

  describe('Error Handling', () => {
    it('should_show_network_error_when_api_returns_network_error', async () => {
      const error = { networkError: true }
      apiClient.post.mockRejectedValue(error)

      wrapper.vm.selectedFile = mockFile
      await wrapper.vm.submitFile()

      expect(wrapper.vm.isNetworkError).toBe(true)
      expect(wrapper.find('.error-instruction').text()).toContain('internet connection')
    })

    it('should_format_server_errors_when_api_returns_validation_errors', async () => {
      const error = {
        serverError: true,
        message: 'Validation Error',
        details: ['Error line 1', '', 'Error line 3'],
        validationError: true,
      }

      apiClient.post.mockRejectedValue(error)
      wrapper.vm.selectedFile = mockFile
      await wrapper.vm.submitFile()

      expect(wrapper.vm.formattedDetails).toEqual(['Error line 1', 'Error line 3'])
      expect(wrapper.vm.showFeatureError).toBe(true)
    })

    it('should_normalize_error_details_when_receiving_string_error', async () => {
      const error = {
        serverError: true,
        message: 'Server Error',
        details: [],
      }

      apiClient.post.mockRejectedValue(error)
      wrapper.vm.selectedFile = mockFile
      await wrapper.vm.submitFile()

      expect(wrapper.vm.errorDetails).toEqual([])
    })
  })

  describe('Computed Properties', () => {
    it('should_filter_empty_lines_when_formatting_error_details', async () => {
      await wrapper.setData({
        errorDetails: ['Valid line', '', '  ', 'Another valid line'],
      })

      expect(wrapper.vm.formattedDetails).toEqual(['Valid line', 'Another valid line'])
    })
  })
})
