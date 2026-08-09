document.getElementById('riskForm').addEventListener('submit', async function(event) {
    event.preventDefault(); //prevent form submission

    const attendance = document.getElementById('attendance').value;
    const assessmentResults = document.getElementById('assessmentResults').value;
    const engagement = document.getElementById('engagement').value;
    const loadingDiv = document.querySelector('.loading');
    const errorDiv = document.querySelector('.error');
    const resultDiv = document.getElementById('result');

    loadingDiv.style.display = 'block';
    errorDiv.style.display = 'none'; //hides previous errors
    resultDiv.innerHTML = ''; //clears the previous results

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content Type': 'application/json'
            },
            body: JSON.stringify({attendance, assessmentResults, engagement})
        });

        if (!response.ok) {
            throw new Error('Network response was not ok');
        }

        const data = await response.json();
        resultDiv.innerHTML = `<strong>Risk Level:</strong>
        ${data.riskLevel} <br><strong>Explanation:</string>
        ${data.explanation}`;
    } catch (error) {
        errorDiv.textContent = 'Error: ' + error.message;
        errorDiv.style.display = 'block';
    } finally {
        loadingDiv.style.display = 'none';
    }
});