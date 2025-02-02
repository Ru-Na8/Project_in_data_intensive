import { createRouter, createWebHistory } from 'vue-router';

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      name: 'home',
      // Set ExpertScore.vue as the home page for now
      component: () => import('@/views/ExpertScore.vue'),
    },
  ],
});

export default router;
