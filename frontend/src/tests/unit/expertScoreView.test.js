import { describe, it, expect, beforeEach, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import ExpertScoreView from '../../views/ExpertScore.vue'
import config from '../../config.js'

vi.mock('../../components/PredictionForm.vue', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    template: '<div class="prediction-form-stub"></div>',
    props: ['title', 'iconSrc', 'iconAlt', 'endpoint', 'sectionId'],
  }
})

describe('ExpertScoreView Component', () => {
  let wrapper
  const mockConfig = {
    VUE_APP_API_URL: 'https://api.example.com/',
    VUE_APP_EXPERT_SCORE_PREDICT: 'expert/predict',
  }

  beforeEach(() => {
    config.VUE_APP_API_URL = mockConfig.VUE_APP_API_URL
    config.VUE_APP_EXPERT_SCORE_PREDICT = mockConfig.VUE_APP_EXPERT_SCORE_PREDICT

    wrapper = mount(ExpertScoreView)
  })

  describe('Component Rendering', () => {
    it('should_render_prediction_form_component_when_mounted', () => {
      expect(wrapper.findComponent({ name: 'PredictionForm' }).exists()).toBe(true)
    })
  })

  describe('Prop Validation', () => {
    it('should_pass_correct_static_props_to_prediction_form_when_initialized', () => {
      const predictionForm = wrapper.findComponent({ name: 'PredictionForm' })

      expect(predictionForm.props()).toMatchObject({
        title: 'Expert Score Prediction',
        iconSrc: 'linear-regression.png',
        iconAlt: 'Expert Score Icon',
        sectionId: 'expert-score',
      })
    })

    it('should_compute_correct_api_endpoint_when_created', () => {
      expect(wrapper.vm.apiEndpoint).toBe(
        `${mockConfig.VUE_APP_API_URL}${mockConfig.VUE_APP_EXPERT_SCORE_PREDICT}`,
      )
    })

    it('should_pass_dynamic_endpoint_prop_to_prediction_form_when_created', () => {
      const predictionForm = wrapper.findComponent({ name: 'PredictionForm' })
      expect(predictionForm.props('endpoint')).toBe(wrapper.vm.apiEndpoint)
    })
  })

  describe('Configuration Handling', () => {
    it('should_handle_empty_config_values_when_initialized', async () => {
      config.VUE_APP_API_URL = ''
      config.VUE_APP_EXPERT_SCORE_PREDICT = ''

      const emptyConfigWrapper = mount(ExpertScoreView)
      expect(emptyConfigWrapper.vm.apiEndpoint).toBe('')
    })
  })
})
