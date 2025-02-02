<template>
  <div class="container">
    <!-- Expert Score Prediction Section -->
    <section id="expert-score">
      <h2>Expert Score Prediction</h2>
      <form @submit.prevent="submitFeature" class="prediction-form">
        <!-- Single Feature Input -->
        <div class="feature-input">
          <label for="feature-input">Enter Feature Value:</label>
          <input
            type="number"
            step="any"
            v-model="featureValue"
            id="feature-input"
            placeholder="Enter feature value"
            required
          />
        </div>
        <button type="submit">Get Expert Score</button>
      </form>
      <!-- Result Display -->
      <div class="result" v-if="score !== null || errorMessage">
        <h3>Expert Score:</h3>
        <p id="score">{{ score !== null ? score : '-' }}</p>
        <div id="error-message" v-if="errorMessage">{{ errorMessage }}</div>
      </div>
    </section>
  </div>
</template>

<script>

export default {
  data() {
    return {
      featureValue: null,
      score: null,
      errorMessage: '',
    };
  },
  methods: {
    submitFeature() {
      // Reset state
      this.errorMessage = '';
      this.score = null;

      // Validate input
      if (this.featureValue === null || this.featureValue === '') {
        this.errorMessage = 'Please enter a feature value.';
        return;
      }

      // Convert input to a float
      const floatValue = parseFloat(this.featureValue);

      // Check if the conversion is valid
      if (isNaN(floatValue)) {
        this.errorMessage = 'Please enter a valid feature.';
        return;
      }

      // Calculate score (testing to be replaced with api call)
      this.score = this.calculateScore(floatValue);
    },
    calculateScore(value) {
      return value.toFixed(2);
    },
  },
};
</script>

<style scoped>
.container {
  max-width: 800px;
  margin: 0 auto;
  background-color: #f5f5f7;
  border-radius: 18px;
  box-shadow: 8px 8px 16px 0 rgba(0, 0, 0, 0.08);
  padding: 30px;
}

h2 {
  font-size: 28px;
  font-weight: 700;
  margin-bottom: 20px;
  color: #1d1d1f;
}

label {
  font-size: 16px;
  font-weight: 500;
  color: #1d1d1f;
  display: block;
  margin-bottom: 10px;
}

input[type="number"] {
  width: 100%;
  padding: 12px;
  border: 1px solid #d2d2d7;
  border-radius: 12px;
  font-size: 16px;
  margin-bottom: 20px;
  background-color: #fafafc;
  transition: border-color 0.3s ease;
}

input[type="number"]:focus {
  border-color: #007aff;
  outline: none;
}

button {
  background-color: #0071e3;
  color: #ffffff;
  border: none;
  padding: 12px 24px;
  border-radius: 12px;
  font-size: 16px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.3s ease;
}

button:hover {
  background-color: #0063cc;
}

.result {
  margin-top: 30px;
  padding: 20px;
  background-color: #fafafc;
  border-radius: 12px;
  border: 1px solid #d2d2d7;
}

.result h3 {
  font-size: 20px;
  font-weight: 600;
  color: #1d1d1f;
  margin-bottom: 10px;
}

.result p {
  font-size: 18px;
  color: #1d1d1f;
  margin-bottom: 20px;
}

#error-message {
  color: #ff3b30;
  font-size: 16px;
  margin-top: 10px;
}

.feature-input {
  margin-bottom: 20px;
}
</style>
