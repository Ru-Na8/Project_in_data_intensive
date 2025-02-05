<template>
  <div class="container">
    <section id="expert-score">
      <h2>Expert Score Prediction</h2>
      <form @submit.prevent="submitFile" class="prediction-form">
        <div class="file-input">
          <label for="csv-input">Upload CSV File:</label>
          <input
            type="file"
            @change="handleFileUpload"
            id="csv-input"
            accept=".csv"
            required
          />
        </div>
        <button type="submit" :disabled="!selectedFile">Get Expert Score</button>
      </form>

      <div class="result" v-if="scores.length || errorMessage">
        <h3>Expert Score(s)</h3>
        <div class="scores-list">
          <div v-for="(score, index) in scores" :key="index">
            Prediction {{ index + 1 }}: {{ score }}
          </div>
        </div>
        <div id="error-message" v-if="errorMessage">{{ errorMessage }}</div>
      </div>
    </section>
  </div>
</template>

<script>
export default {
  data() {
    return {
      selectedFile: null,
      scores: [],
      errorMessage: '',
    };
  },
  methods: {
    handleFileUpload(event) {
      this.selectedFile = event.target.files[0];
      this.errorMessage = '';
      this.scores = [];
    },
    async submitFile() {
      try {
        this.errorMessage = '';
        this.scores = [];

        if (!this.selectedFile) {
          this.errorMessage = 'Please select a CSV file.';
          return;
        }

        const formData = new FormData();
        formData.append('file', this.selectedFile);

        const response = await fetch('http://localhost:5000/predict', {
          method: 'POST',
          body: formData
        });

        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        this.scores = data.expert_scores;
      } catch (error) {
        this.errorMessage = `Error: ${error.message}`;
      }
    }
  }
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

.file-input {
  margin-bottom: 20px;
}

label {
  font-size: 16px;
  font-weight: 500;
  color: #1d1d1f;
  display: block;
  margin-bottom: 10px;
}

input[type="file"] {
  width: 100%;
  padding: 12px;
  border: 1px solid #d2d2d7;
  border-radius: 12px;
  font-size: 16px;
  margin-bottom: 20px;
  background-color: #fafafc;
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

button:hover:not(:disabled) {
  background-color: #0063cc;
}

button:disabled {
  background-color: #999;
  cursor: not-allowed;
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

.scores-list {
  font-size: 16px;
  color: #1d1d1f;
  margin-bottom: 20px;
}

.scores-list > div {
  margin-bottom: 8px;
}

#error-message {
  color: #ff3b30;
  font-size: 16px;
  margin-top: 10px;
}
</style>
