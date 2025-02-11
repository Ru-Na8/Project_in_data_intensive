<template>
  <div class="container">
    <section :id="sectionId">
      <img :src="iconSrc" :alt="iconAlt" class="icon" />
      <h2>{{ title }}</h2>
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
        <button type="submit" :disabled="!selectedFile">Predict</button>
      </form>

      <div class="result" v-if="predictions.length || errorMessage">
        <h3>Prediction(s)</h3>
        <div class="predictions-list">
          <div v-for="(prediction, index) in predictions" :key="index">
            Prediction {{ index + 1 }}: {{ prediction }}
          </div>
        </div>
        <div id="error-message" v-if="errorMessage">{{ errorMessage }}</div>
      </div>
    </section>
  </div>
</template>

<script>
export default {
  props: {
    title: String,
    iconSrc: String,
    iconAlt: String,
    endpoint: String,
    sectionId: String
  },
  data() {
    return {
      selectedFile: null,
      predictions : [],
      errorMessage: '',
    };
  },
  methods: {
    handleFileUpload(event) {
      this.selectedFile = event.target.files[0];
      this.errorMessage = '';
      this.predictions = [];
    },
    async submitFile() {
      try {
        this.errorMessage = '';
        this.predictions = [];

        if (!this.selectedFile) {
          this.errorMessage = 'Please select a CSV file.';
          return;
        }

        const formData = new FormData();
        formData.append('file', this.selectedFile);

        const response = await fetch(this.endpoint, {
          method: 'POST',
          body: formData
        });

        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        this.predictions = data.predictions;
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
  margin-top: 100px;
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

.icon {
  width: 50px;
  height: auto;
  margin-right: 8px;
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

.predictions-list {
  font-size: 16px;
  color: #1d1d1f;
  margin-bottom: 20px;
}

.predictions-list > div {
  margin-bottom: 8px;
}

#error-message {
  color: #ff3b30;
  font-size: 16px;
  margin-top: 10px;
}
</style>
