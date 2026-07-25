const url = "http://127.0.0.1";

async function checkDepression(modelType) {
    const text = document.getElementById("textInput").value;
    if (text === "") {
        alert("Please enter some text");
        return;
    }

    const modelEndpoint = modelType === 'nb' ? `${url}/predict/nb` : `${url}/predict/nn`;

    try {
        const response = await fetch(modelEndpoint, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text: text })
        });

        const result = await response.json();
        const resultDivId = modelType === 'nb' ? "nbResult" : "nnResult";
        const resultTextId = modelType === 'nb' ? "nbResultText" : "nnResultText";
        const resultDiv = document.getElementById(resultDivId);
        const resultText = document.getElementById(resultTextId);

        if (result.prediction === 1) {  // Assuming 1 is POSITIVE for depression
            resultText.textContent = "POSITIVE 💀";
            resultText.className = "positive";
        } else {
            resultText.textContent = "NEGATIVE 😄";
            resultText.className = "negative";
        }

        resultDiv.style.display = "block";
    } catch (error) {
        console.error("Error:", error);
        alert("Something went wrong! Please try again.");
    }
}

document.getElementById("textInput").addEventListener("focus", function() {
    document.getElementById("nbResult").style.display = "none";
    document.getElementById("nnResult").style.display = "none";
});
