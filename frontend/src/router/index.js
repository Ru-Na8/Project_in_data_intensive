import { createRouter, createWebHistory } from 'vue-router';

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      name: 'home',
      component: () => import('@/views/ExpertScore.vue'),
    },
    {
      path: '/expert-score',
      name: 'expertScore',
      component: () => import('@/views/ExpertScore.vue'),
    },
    {
      path: '/weakest-link',
      name: 'weakestLink',
      component: () => import('@/views/WeakestLink.vue'),
    },
  ],
});

export default router;
