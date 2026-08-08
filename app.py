from email import message

from flask import Flask, request, jsonify, app
from flask_cors import CORS

from predict import predict_student
from gemini_service import explain_prediction

from database import engine
from sqlalchemy import text

import hashlib

#Create flask app

app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "application": "Academic risk prediction API",
        "version": "1.0",
        "status": "Running"
    })

#Health check

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status":"Healthy"})

#Validation function

def validate_student_data(data):
    required_fields = [
        "attendance_percentage",
        "test_average",
        "assignment_average",
        "moodle_activity",
        "missed_submissions",
        "missed_test_days"
    ]

    for field in required_fields:
        if field not in data:
            return False, f"Missing field {field}"

    #Validate ranges

    if not (0 <= data["attendance_percentage"] <= 100):
        return False, f"Attendance percentage must be between 0 and 100"

    if not (0 <= data["test_average"] <= 100):
        return False, f"Test average must be between 0 and 100"

    if not (0 <= data["assignment_average"] <= 100):
        return False, f"Assignment average must be between 0 and 100"

    if not (0 <= data["moodle_activity"] <= 25):
        return False, f"Moodle activity must be between 0 and 25"

    if not (0 <= data["missed_submissions"] <= 8):
        return False, f"Missed submissions must be between 0 and 8"

    if not (0 <= data["missed_test_days"] <= 3):
        return False, f"Missed test days must be between 0 and 3"

    return True, ""

#Cache key generator

def generate_cache_key(data):
    combined = f"{data['attendance_percentage']}_{data['test_average']}_{data['assignment_average']}_{data['moodle_activity']}_{data['missed_submissions']}_{data['missed_test_days']}"
    return hashlib.sha256(combined.encode()).hexdigest()

#predict endpoint

@app.route("/predict", methods=["POST"])
def predict():

    try:
        #read JSON from frontend
        data = request.get_json()
        if data is None:
            return jsonify({
                "success": False,
                "message": "No JSON data received"
            }), 400

        #validate input
        valid, message = validate_student_data(data)
        if not valid:
            return jsonify({
                "success": False,
                "message": message
            }),400

    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }),500

    cache_key = generate_cache_key(data)

    with engine.connect() as conn:
        result = conn.execute(text("SELECT cached_response FROM cache WHERE cache_key = :key"), {"key": cache_key})
        row = result.fetchone()

    #make machine learning prediction

    prediction = predict_student(
        attendance_percentage=data["attendance_percentage"],
        test_average=data["test_average"],
        assignment_average=data["assignment_average"],
        moodle_activity=data["moodle_activity"],
        missed_submissions=data["missed_submissions"],
        missed_test_days=data["missed_test_days"]
    )

# generate gemini explanation

    if row:
        explanation = row[0]
    else:
        explanation = explain_prediction(
            prediction=prediction,
            attendance=data["attendance_percentage"],
            test=data["test_average"],
            assignment=data["assignment_average"],
            moodle=data["moodle_activity"],
            missed=data["missed_submissions"],
            missedtest=data["missed_test_days"]
        )
        with engine.connect() as conn:
            if not explanation.startswith("Gemini Error:"):
                conn.execute(
                    text("INSERT INTO cache (cache_key, cached_response) VALUES (:key, :response)"),
                    {"key": cache_key, "response": explanation}
                )
                conn.commit()

    #Return response

    return jsonify({
        "success": True,
        "prediction": prediction,
        "student_data": {
            "attendance_percentage":
                data["attendance_percentage"],
            "test_average":
                data["test_average"],
            "assignment_average":
                data["assignment_average"],
            "moodle_activity":
                data["moodle_activity"],
            "missed_submissions":
                data["missed_submissions"],
            "missed_test_days":
                data["missed_test_days"]
        },
        "gemini_explanation": explanation
    }), 200

#404 error handling

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "message": "Endpoint not found"
    }),404

#500 error

@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({
        "success": False,
        "message": "Internal server error"
    }),500

#start application

if __name__ == "__main__":
    print("\n")
    print("==========================================")
    print("Academic Risk Prediction API")
    print("==========================================")
    print("Server is running...")
    print("API URL:")
    print("http://127.0.0.1:5000")
    print("")
    print("Available Endpoints")
    print("------------------------------------------")
    print("GET    /")
    print("GET    /health")
    print("POST   /predict")
    print("------------------------------------------")
    print("Press CTRL+C to stop the server.")
    print("==========================================")
    print("\n")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )