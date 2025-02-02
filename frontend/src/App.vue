<template>
  <div id="app">
    <nav>
      <router-link to="/">Expert Score Prediction</router-link>
    </nav>
    <router-view />
  </div>
</template>

<script>
export default {
  name: 'App',
};
</script>

<style>
#app {
  font-family: 'Inter', sans-serif;
  text-align: center;
  color: #1d1d1f;
  margin-top: 20px;
}

nav {
  margin-bottom: 30px;
}

nav a {
  font-weight: 500;
  color: #0071e3;
  text-decoration: none;
  margin: 0 10px;
}

nav a.router-link-exact-active {
  color: #0063cc;
  border-bottom: 2px solid #0063cc;
}
</style>
