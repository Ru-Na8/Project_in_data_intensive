import { describe, it, expect, beforeEach, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import WeakestLinkView from '../../views/WeakestLink.vue'
import config from '../../config.js'

vi.mock('../../components/PredictionForm.vue', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    template: '<div class="prediction-form-stub"></div>',
    props: ['title', 'iconSrc', 'iconAlt', 'endpoint', 'sectionId'],
  }
})

describe('WeakestLinkView Component', () => {
  let wrapper
  const mockConfig = {
    VUE_APP_WEAKEST_LINK_PREDICT: '/api/v1/weakest-link/predict',
  }

  beforeEach(() => {
    config.VUE_APP_WEAKEST_LINK_PREDICT = mockConfig.VUE_APP_WEAKEST_LINK_PREDICT
    wrapper = mount(WeakestLinkView)
  })

  describe('Component Rendering', () => {
    it('should_render_prediction_form_component_when_mounted', () => {
      expect(wrapper.findComponent({ name: 'PredictionForm' }).exists()).toBe(true)
    })
  })

  describe('Prop Validation', () => {
    it('should_pass_correct_static_props_to_prediction_form', () => {
      const predictionForm = wrapper.findComponent({ name: 'PredictionForm' })

      expect(predictionForm.props()).toMatchObject({
        title: 'Weakest Link Classification',
        iconSrc: 'classification.png',
        iconAlt: 'Weakest Link Icon',
        sectionId: 'weakest-link',
      })
    })

    it('should_compute_correct_endpoint_from_config', () => {
      expect(wrapper.vm.computedEndpoint).toBe(mockConfig.VUE_APP_WEAKEST_LINK_PREDICT)
    })

    it('should_pass_computed_endpoint_as_prop', () => {
      const predictionForm = wrapper.findComponent({ name: 'PredictionForm' })
      expect(predictionForm.props('endpoint')).toBe(wrapper.vm.computedEndpoint)
    })
  })

  describe('Configuration Handling', () => {
    it('should_handle_empty_config_value_for_weakest_link_predict', async () => {
      config.VUE_APP_WEAKEST_LINK_PREDICT = ''
      const emptyConfigWrapper = mount(WeakestLinkView)
      expect(emptyConfigWrapper.vm.computedEndpoint).toBe('')
    })
  })
})
