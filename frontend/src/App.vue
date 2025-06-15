<template>
  <div id="app">
    <NavBar />
    <router-view />
  </div>
</template>

<script>
import NavBar from './components/NavBar.vue'

export default {
  name: 'App',
  components: {
    NavBar,
  },
  mounted() {
    const link = document.querySelector("link[rel~='icon']") || document.createElement('link');
    link.rel = 'icon';
    link.type = 'image/png';
    link.href = '/logo.png';
    document.head.appendChild(link);

    // Optional: Set page title
    document.title = 'Squat Form Analyzer';
  }
}
</script>

<style>
body {
  background-color: #fafafc;

}

#app {
  font-family:
    SF Pro Display,
    SF Pro Icons,
    Helvetica Neue,
    Helvetica,
    Arial,
    sans-serif;
  text-align: center;
  color: #1d1d1f;
}
</style>
