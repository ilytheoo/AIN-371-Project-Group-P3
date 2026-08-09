import joblib
import pandas as pd

try:

    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")
    print("Machine learning model loaded successfully.")

except Exception as e:

    print("Error loading model files.")
    print(e)
    exit()

#Feature names

FEATURE_NAMES = ["attendance_percentage","test_average","assignment_average","moodle_activity","missed_submissions","missed_test_days"]

#prediction function

def predict_student(attendance_percentage,test_average,assignment_average,moodle_activity,missed_submissions,missed_test_days):
    student = pd.DataFrame([{
        "attendance_percentage": attendance_percentage,
        "test_average": test_average,
        "assignment_average": assignment_average,
        "moodle_activity": moodle_activity,
        "missed_submissions": missed_submissions,
        "missed_test_days": missed_test_days
    }])

    #scale data
    student_scaled = scaler.transform(student)
    #predict
    prediction = model.predict(student_scaled)
    #convert number back to text
    risk = label_encoder.inverse_transform(prediction)

    return risk[0]

#operational probability function

def predict_probability(attendance_percentage,test_average,assignment_average,moodle_activity,missed_submissions,missed_test_days):
    student = pd.DataFrame([{
        "attendance_percentage": attendance_percentage,
        "test_average": test_average,
        "assignment_average": assignment_average,
        "moodle_activity": moodle_activity,
        "missed_submissions": missed_submissions,
        "missed_test_days": missed_test_days
    }])

    student_scaled = scaler.transform(student)

    if hasattr(model, "predict_proba"):
        probabilties = model.predict_proba(student_scaled)[0]
        classes = label_encoder.inverse_transform(range(len(probabilties)))

        result = {}

        for i in range(len(classes)):
            result[classes[i]] = round(probabilties[i] *100,2)
        return result
    return None

#Test the model

if __name__ == "__main__":
    test_attendance = 25
    test_test_average = 38
    test_assignment_average = 35
    test_moodle_activity = 2
    test_missed_submissions = 6
    test_missed_test_days = 3

    prediction = predict_student(
        attendance_percentage=test_attendance,
        test_average=test_test_average,
        assignment_average=test_assignment_average,
        moodle_activity=test_moodle_activity,
        missed_submissions=test_missed_submissions,
        missed_test_days=test_missed_test_days
    )

    print("\n")
    print(prediction)

    probabilities = predict_probability(
        attendance_percentage=test_attendance,
        test_average=test_test_average,
        assignment_average=test_assignment_average,
        moodle_activity=test_moodle_activity,
        missed_submissions=test_missed_submissions,
        missed_test_days=test_missed_test_days
    )

    if probabilities:
        print("\n")
        print("Prediction Probabilities:")
        print("\n")

        for risk, probability in probabilities.items():
            print(f"{risk}: {probability}%")