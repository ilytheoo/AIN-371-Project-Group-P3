# ==========================================================
# IMPORTS
# ==========================================================

import os

from dotenv import load_dotenv
from openai import OpenAI
 
# ==========================================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise Exception("NVIDIA API key not found in .env file.")

# ==========================================================
# NVIDIA CLIENT
# ==========================================================

#client = OpenAI(
#    api_key=API_KEY,
#    base_url="https://integrate.api.nvidia.com/v1",
#    timeout=3000,
#)

#MODEL_NAME = "google/gemma-4-31b-it"
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

MODEL_NAME = "openai/gpt-oss-120b"

# ==========================================================
# GENERATE EXPLANATION
# ==========================================================

def explain_prediction(
    prediction,
    attendance,
    test,
    assignment,
    moodle,
    missed,
    missedtest
):

    prompt = f"""
You are an academic support assistant.

A machine learning model has predicted that the student is:

{prediction}

Student Information

Attendance Percentage: {attendance}%

Test Average: {test}%

Assignment Average: {assignment}%

Moodle Activity: {moodle}

Missed Submissions: {missed}

Missed Tests: {missedtest}

Your task is to explain WHY the model may have made this prediction.

Rules:

1. Do NOT change the prediction.
2. Do NOT invent marks or attendance.
3. Do NOT state the student WILL fail.
4. Explain the factors that contributed to the prediction.
5. Suggest supportive interventions.
6. Mention that this is ONLY an early-warning indicator.
7. Keep the explanation between 100 and 150 words.
8. Use professional and supportive language.
"""

    try:
        print(MODEL_NAME)
        print("Connecting to NVIDIA...", flush=True)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful academic support assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=300

        )
        print("NVIDIA responded!", flush=True)
        return response.choices[0].message.content

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"NVIDIA API Error: {str(e)}"


# ==========================================================
# CHATBOT
# ==========================================================

def chat_with_student(question, prediction, student, conversation):

    system_prompt = f"""
You are an AI Academic Support Assistant.

The student has already received this prediction:

Prediction: {prediction}

Student Information:

Attendance: {student['attendance_percentage']}%
Test Average: {student['test_average']}%
Assignment Average: {student['assignment_average']}%
Moodle Activity: {student['moodle_activity']}
Missed Submissions: {student['missed_submissions']}
Missed Test Days: {student['missed_test_days']}

You must ONLY answer questions related to:

• Academic performance
• Academic risk prediction
• Attendance
• Test marks
• Assignment marks
• Moodle activity
• Missed submissions
• Missed test days
• Study skills
• Time management
• Improving academic performance
• Academic support services

If the student asks anything outside these topics, politely reply:

"I'm only able to answer questions about your academic risk prediction and ways to improve your academic performance."

Do not answer questions about politics, programming, mathematics, sports, current events, or any unrelated topic.

Keep answers between 50 and 150 words.
Be supportive, encouraging and professional.
"""

    try:

        messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

        # Add previous conversation
        messages.extend(conversation)

        response = client.chat.completions.create(

            model=MODEL_NAME,

            messages=messages,

            temperature=0.3,

            max_tokens=150

        )

        return response.choices[0].message.content

    except Exception as e:

        return f"NVIDIA API Error: {str(e)}"

# ==========================================================
# GENERATE SUMMARY
# ==========================================================

def generate_summary(prediction):

    summaries = {

        "Low":
            "The student currently appears to be performing well with a low predicted academic risk.",

        "Moderate":
            "The student may require additional monitoring and academic support to prevent future difficulties.",

        "High":
            "The student may benefit from immediate academic intervention and closer monitoring."

    }

    return summaries.get(
        prediction,
        "No summary available."
    )

# ==========================================================
# TEST
# ==========================================================

if __name__ == "__main__":

    prediction = "Moderate"

    explanation = explain_prediction(

        prediction=prediction,

        attendance=72,

        test=68,

        assignment=65,

        moodle=25,

        missed=1,

        missedtest=3

    )

    print("\nPrediction")
    print("--------------------------------")
    print(prediction)

    print("\nSummary")
    print("--------------------------------")
    print(generate_summary(prediction))

    print("\nAI Explanation")
    print("--------------------------------")
    print(explanation)