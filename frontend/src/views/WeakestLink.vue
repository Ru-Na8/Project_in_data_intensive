<template>
  <PredictionForm
    title="Weakest Link Classification"
    icon-src="classification.png"
    icon-alt="Weakest Link Icon"
    :endpoint="computedEndpoint"
    section-id="weakest-link"
  />
</template>

<script>
import PredictionForm from '../components/prediction-form.vue';
import config from '../config.js';

export default {
  components: {
    PredictionForm
  },
  computed: {
    computedEndpoint() {
      return `${config.VUE_APP_API_URL}${config.VUE_APP_WEAKEST_LINK_PREDICT}`;
    }
  }
};
</script>
