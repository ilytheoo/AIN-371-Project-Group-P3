const form = document.getElementById("riskForm");
const loading = document.querySelector(".loading");
const error = document.querySelector(".error");
const result = document.getElementById("result");

// Chatbot elements
const chatSection = document.getElementById("chatSection");
const chatHistory = document.getElementById("chatHistory");
const chatInput = document.getElementById("chatInput");
const sendButton = document.getElementById("sendButton");

// Store prediction and student info
let latestPrediction = "";
let latestStudent = {};
let conversation = [];

console.log("Form:", form);
console.log("Loading:", loading);
console.log("Error:", error);
console.log("Result:", result);

// PREDICT STUDENT RISK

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

        // Save student information
        latestPrediction = data.prediction;
        latestStudent = studentData;

        // Clear previous chat and show StudyBuddy's introduction
        conversation = [];
        chatHistory.innerHTML = `
            <p class="chat-msg chat-msg--ai">
                <strong>StudyBuddy:</strong>
                Hi! 👋 I'm StudyBuddy, your academic support assistant.
                I can help you understand your risk prediction and explain
                what factors may be affecting it. Ask me anything about your results:)
            </p>
        `;

        // Show chatbot
        chatSection.style.display = "block";

        result.style.display = "block";
        result.innerHTML = `
            <h2>Prediction Result</h2>
            <p><strong>Prediction:</strong> ${data.prediction}</p>
            <p><strong>Summary:</strong> ${data.summary}</p>
            <p><strong>Explanation:</strong><br>${data.explanation}</p>
        `;
    } catch (err) {
        loading.style.display = "none";
        error.style.display = "block";
        error.textContent = "Unable to connect to the server.";
        console.error(err);
    }
});

// CHATBOT

sendButton.addEventListener("click", async function () {
    const question = chatInput.value.trim();

    if (question === "") return;

    // Display user message
    chatHistory.innerHTML += `
        <p class="chat-msg chat-msg--user">
            <strong>You:</strong> ${question}
        </p>
    `;

    conversation.push({
        role: "user",
        content: question
    });

    chatInput.value = "";

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question,
                prediction: latestPrediction,
                student: latestStudent,
                conversation: conversation
            })
        });

        const data = await response.json();

        chatHistory.innerHTML += `
            <p class="chat-msg chat-msg--ai">
                <strong>StudyBuddy:</strong> ${data.response}
            </p>
        `;

        conversation.push({
            role: "assistant",
            content: data.response
        });

        chatHistory.scrollTop = chatHistory.scrollHeight;
    } catch (err) {
        chatHistory.innerHTML += `
            <p class="chat-msg chat-msg--ai">
                <strong>StudyBuddy:</strong> Unable to contact the server.
            </p>
        `;

        console.error(err);
    }
});

// PRESS ENTER TO SEND MESSAGE

chatInput.addEventListener("keypress", function (e) {
    if (e.key === "Enter") {
        e.preventDefault();
        sendButton.click();
    }
});