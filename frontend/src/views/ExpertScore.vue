<template>
  <PredictionForm
    title="Expert Score Prediction"
    icon-src="linear-regression.png"
    icon-alt="Expert Score Icon"
    :endpoint="apiEndpoint"
    section-id="expert-score"
  />
</template>

<script>
import PredictionForm from '../components/prediction-form.vue';
import config from '../config.js';

export default {
  components: {
    PredictionForm
  },
  data() {
    return {
      apiEndpoint: `${config.VUE_APP_API_URL}${config.VUE_APP_EXPERT_SCORE_PREDICT}`
    };
  }
};
</script>
