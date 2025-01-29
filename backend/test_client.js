async function uploadStatus(file) {
    let formData = new FormData();
    formData.append("file", file);

    let response = await fetch("http://127.0.0.1:5000/train", { // Corrected endpoint
        method: "POST",
        body: formData
    });

    let data = await response.json();
    console.log("Status Response:", data);
}

async function handlePredict(file) {
    let formData = new FormData();
    formData.append("file", file);

    let response = await fetch("http://127.0.0.1:5000/predict", { // Corrected endpoint
        method: "POST",
        body: formData
    });

    let data = await response.json();
    console.log("Prediction Response:", data);
}

async function getMetrics() {
    let response = await fetch("http://127.0.0.1:5000/getMetrics");
    let data = await response.json();
    console.log("Metrics:", data);
}

// Example HTML usage
document.getElementById("uploadForm").addEventListener("submit", function(event) {
    event.preventDefault();
    let file = document.getElementById("fileInput").files[0];
    if (file) {
        uploadStatus(file);
        handlePredict(file);
    }
});
