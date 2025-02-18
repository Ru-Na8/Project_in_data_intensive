<template>
  <body>
    <div id="app">
      <NavBar />
      <router-view />
    </div>
  </body>
</template>

<script>
import NavBar from './components/NavBar.vue'

export default {
  name: 'App',
  components: {
    NavBar,
  },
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
