import os
from xmlrpc import client

from dotenv import load_dotenv
from google import genai

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise Exception("Gemini API key not found in .env file.")

#configure

client = genai.Client(api_key=API_KEY)

def explain_prediction(prediction, attendance, test, assignment, moodle, missed, missedtest):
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
7. Keep the explanation between 120 and 200 words.
8. Use professional and supportive language.
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        if response.text:
            return response.text

        return "No explanation was generated."

    except Exception as e:

        return f"Gemini Error: {str(e)}"

#summary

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

#test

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


    print("\nGemini Explanation")
    print("--------------------------------")
    print(explanation)