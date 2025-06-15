import { createApp } from 'vue'
import { createPinia } from 'pinia'

import App from './App.vue'
import router from './router'
import videoQualityService from './services/videoQualityService'

// Preload the video quality model
videoQualityService.initialize().catch(error => {
  console.error('Failed to preload video quality model:', error)
})

const app = createApp(App)

app.use(createPinia())
app.use(router)

app.mount('#app')
