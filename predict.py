import joblib
import pandas as pd

from train_model import result

try:

    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")
    print("Machine learning model loaded successfully.")

except Exception as e:

    print("Error loading model files.")
    print(e)
    exit()

#Feature names

FEATURE_NAMES = ["attendance_percentage","quiz_average","assignment_average","moodle_activity",
    "missed_submissions","previous_gpa"]

#prediction function

def predict_student(attendance_percentage,quiz_average,assignment_average,moodle_activity,missed_submissions,previous_gpa):

    student = pd.DataFrame([{
        "attendance_percentage": attendance_percentage,
        "quiz_average": quiz_average,
        "assignment_average": assignment_average,
        "moodle_activity": moodle_activity,
        "missed_submissions": missed_submissions,
        "previous_gpa": previous_gpa
    }])

    #scale data
    student_scaled = scaler.transform(student)
    #predict
    prediction = model.predict(student_scaled)
    #convert number back to text
    risk = label_encoder.inverse_transform(prediction)

    return risk[0]

#operational probability function

def predict_probability(attendance_percentage,quiz_average,assignment_average,moodle_activity,missed_submissions,previous_gpa):
    student = pd.DataFrame([{
        "attendance_percentage": attendance_percentage,
        "quiz_average": quiz_average,
        "assignment_average": assignment_average,
        "moodle_activity": moodle_activity,
        "missed_submissions": missed_submissions,
        "previous_gpa": previous_gpa
    }])

    student_scaled = scaler.transform(student)

    if hasattr(student_scaled, "predict_proba"):
        probabilties = model.predict_proba(student_scaled)[0]
        classes = label_encoder.inverse_transform(range(len(probabilties)))

        result = {}

        for i in range(len(classes)):
            result[classes[i]] = round(probabilties[i] *100,2)
        return result
    return None

#Test the model

if __name__ == "__main__":
    prediction = predict_student(
        attendance_percentage=82,
        quiz_average=74,
        assignment_average=79,
        moodle_activity=70,
        missed_submissions=1,
        previous_gpa=76
    )

    print("\n")
    print(prediction)

    probabilities = predict_probability(
        attendance_percentage=82,
        quiz_average=74,
        assignment_average=79,
        moodle_activity=70,
        missed_submissions=1,
        previous_gpa=76
    )

    if probabilities:
        print("\n")
        print("Prediction Probabilities:")
        print("\n")

        for risk, probability in probabilities.items():
            print(f"{risk}: {probability*100}%")