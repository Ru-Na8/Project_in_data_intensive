async function predictExpertScore(features) {
    let data = { features: features };

    let response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    });

    let result = await response.json();
    
    document.getElementById("predictionResult").innerText = `Expert Score: ${result.expert_score}`;
}


// Handle form submission
document.getElementById("predictForm").addEventListener("submit", function(event) {
    event.preventDefault();

    let inputText = document.getElementById("featuresInput").value.trim();

    if (inputText === "") {
        alert("Please enter some feature values.");
        return;
    }

    let features = inputText.split(",").map(value => parseFloat(value.trim())).filter(value => !isNaN(value));

    if (features.length === 0) {
        alert("Invalid input! Please enter valid numbers separated by commas.");
        return;
    }

    predictExpertScore(features);
});
