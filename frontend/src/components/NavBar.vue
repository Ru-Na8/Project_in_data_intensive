<template>
  <nav class="navbar">
    <div class="navbar__title" @click="goToHome">
      <img src="/logo.png" alt="Logo" class="navbar__logo" />
    </div>
    <div class="navbar__links">
      <router-link
        :to="{ name: 'expertScore' }"
        :class="{ active: view === 'ExpertScore' }"
        data-testid="expert-score-link"
      >
        Expert Score
      </router-link>
      <router-link
        :to="{ name: 'weakestLink' }"
        :class="{ active: view === 'WeakestLink' }"
        data-testid="weakest-link-link"
      >
        Weakest Link
      </router-link>
      <router-link
        :to="{ name: 'poseCapture' }"
        :class="{ active: view === 'PoseCapture' }"
        data-testid="pose-capture-link"
      >
        Pose Capture
      </router-link>
    </div>
  </nav>
</template>

<script>
export default {
  data() {
    return {
      view: 'ExpertScore', // Default view on load
    }
  },
  methods: {
    toggleView() {
      this.view = this.view === 'ExpertScore' ? 'WeakestLink' : 'ExpertScore'
    },
  },
}
</script>

<style scoped>
.navbar {
  background-color: #fafafc;
  display: flex;
  justify-content: space-between;
  padding-right: 460px;
  padding-left: 250px;
  align-items: center;
  height: 100%;
}

.navbar__logo {
  height: 50px;
  width: auto;
}

.navbar__links {
  display: flex;
  gap: 90px;
}

.navbar__links a {
  color: #333336;
  text-decoration: none;
  padding-bottom: 20px;
  font-size: 12px;
  line-height: 1;
  font-weight: 600;
  letter-spacing: 0.007em;
}

.navbar__links a.active {
  font-weight: bold;
  color: black;
}

.navbar__links a:hover {
  color: #1d1d1f;
}
</style>
