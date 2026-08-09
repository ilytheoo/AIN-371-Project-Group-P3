const form = document.getElementById("riskForm");
const loading = document.querySelector(".loading");
const error = document.querySelector(".error");
const result = document.getElementById("result");

console.log("Form:", form);
console.log("Loading:", loading);
console.log("Error:", error);
console.log("Result:", result);

form.addEventListener("submit", async function (e) {

    e.preventDefault();

    loading.style.display = "block";
    error.style.display = "none";
    result.style.display = "none";

    const studentData = {

        attendance_percentage: Number(document.getElementById("attendance").value),

        test_average: Number(document.getElementById("test").value),

        assignment_average: Number(document.getElementById("assignment").value),

        moodle_activity: Number(document.getElementById("moodle").value),

        missed_submissions: Number(document.getElementById("missed").value),

        missed_test_days: Number(document.getElementById("missedtest").value)

    };

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(studentData)

        });

        const data = await response.json();

        loading.style.display = "none";

        if (!response.ok || data.success === false) {

            error.style.display = "block";
            error.textContent = data.message || "Prediction failed.";
            return;

        }

        result.style.display = "block";

        result.innerHTML = `
            <h2>Prediction Result</h2>

            <p><strong>Prediction:</strong> ${data.prediction}</p>

            <p><strong>Summary:</strong> ${data.summary}</p>

            <p><strong>Explanation:</strong><br>${data.explanation}</p>
        `;

    }

    catch (err) {

        loading.style.display = "none";

        error.style.display = "block";

        error.textContent = "Unable to connect to the server.";

        console.error(err);

    }

});