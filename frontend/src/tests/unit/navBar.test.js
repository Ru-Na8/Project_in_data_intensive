import { describe, it, expect, beforeEach, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import Navbar from '../../components/NavBar.vue'
import { RouterLinkStub } from '@vue/test-utils'

describe('Navbar Component', () => {
  let wrapper

  const createWrapper = (view = 'ExpertScore') => {
    return mount(Navbar, {
      data() {
        return { view }
      },
      global: {
        stubs: {
          RouterLink: RouterLinkStub,
        },
        mocks: {
          $router: {
            push: vi.fn(),
          },
        },
      },
    })
  }

  beforeEach(() => {
    wrapper = createWrapper()
  })

  describe('Initial Rendering', () => {
    it('should_display_logo_and_links_when_component_mounts', () => {
      expect(wrapper.find('.navbar__logo').exists()).toBe(true)
      expect(wrapper.findAll('.navbar__links a')).toHaveLength(2)
      expect(wrapper.find('.navbar__links a:first-child').text()).toBe('Expert Score')
      expect(wrapper.find('.navbar__links a:last-child').text()).toBe('Weakest Link')
    })
  })

  describe('Active State Management', () => {
    it('should_apply_active_class_to_weakest_link_when_view_is_weakest_link', async () => {
      const weakestLinkWrapper = createWrapper('WeakestLink')
      const weakestLink = weakestLinkWrapper.find('[data-testid="weakest-link-link"]')
      expect(weakestLink.classes()).toContain('active')
    })

    it('should_update_active_class_after_view_change_when_toggle_view_is_called', async () => {
      await wrapper.setData({ view: 'WeakestLink' })
      const weakestLink = wrapper.find('[data-testid="weakest-link-link"]')
      expect(weakestLink.classes()).toContain('active')
    })
  })

  describe('View Toggling', () => {
    it('should_switch_to_weakest_link_view_when_toggling_from_expert_score', async () => {
      await wrapper.vm.toggleView()
      expect(wrapper.vm.view).toBe('WeakestLink')
    })

    it('should_switch_back_to_expert_score_view_when_toggling_twice', async () => {
      await wrapper.vm.toggleView()
      await wrapper.vm.toggleView()
      expect(wrapper.vm.view).toBe('ExpertScore')
    })
  })
})
