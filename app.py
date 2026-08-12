from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from sqlalchemy import text

from predict import predict_student
from ai_service import explain_prediction, generate_summary, chat_with_student
from database import engine

# Create flask app
app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# Health check
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Healthy"})


# Validation function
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

    # Validate ranges
    if not (0 <= data["attendance_percentage"] <= 100):
        return False, "Attendance percentage must be between 0 and 100"

    if not (0 <= data["test_average"] <= 100):
        return False, "Test average must be between 0 and 100"

    if not (0 <= data["assignment_average"] <= 100):
        return False, "Assignment average must be between 0 and 100"

    if not (0 <= data["moodle_activity"] <= 25):
        return False, "Moodle activity must be between 0 and 25"

    if not (0 <= data["missed_submissions"] <= 8):
        return False, "Missed submissions must be between 0 and 8"

    if not (0 <= data["missed_test_days"] <= 3):
        return False, "Missed test days must be between 0 and 3"

    return True, ""


# Predict endpoint
@app.route("/predict", methods=["POST"])
def predict():
    print("1 - Request received", flush=True)

    try:
        # Read JSON from frontend
        data = request.get_json()

        if data is None:
            return jsonify({
                "success": False,
                "message": "No JSON data received"
            }), 400

        print("2 - JSON received", flush=True)

        # Validate input
        valid, message = validate_student_data(data)

        if not valid:
            return jsonify({
                "success": False,
                "message": message
            }), 400

    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    # Make machine learning prediction
    print("3 - Validation complete", flush=True)

    prediction = predict_student(
        attendance_percentage=data["attendance_percentage"],
        test_average=data["test_average"],
        assignment_average=data["assignment_average"],
        moodle_activity=data["moodle_activity"],
        missed_submissions=data["missed_submissions"],
        missed_test_days=data["missed_test_days"]
    )

    # Generate AI explanation
    print("4 - Prediction:", prediction, flush=True)

    try:
        explanation = explain_prediction(
            prediction=prediction,
            attendance=data["attendance_percentage"],
            test=data["test_average"],
            assignment=data["assignment_average"],
            moodle=data["moodle_activity"],
            missed=data["missed_submissions"],
            missedtest=data["missed_test_days"]
        )

    except Exception as e:
        print("AI Error:", str(e), flush=True)

        explanation = (
            "An AI explanation could not be generated at this time. "
            "The prediction shown above was produced by the trained "
            "machine learning model."
        )

    # Confidence value
    confidence = 95
    low_confidence_flag = confidence < 70

    # Log prediction to database
    print("5 - AI finished", flush=True)

    try:
        with engine.begin() as connection:
            connection.execute(
                text("""
                    INSERT INTO predictions (
                        student_id,
                        risk_level,
                        confidence,
                        low_confidence_flag
                    )
                    VALUES (
                        NULL,
                        :risk_level,
                        :confidence,
                        :low_confidence_flag
                    )
                """),
                {
                    "risk_level": prediction,
                    "confidence": confidence,
                    "low_confidence_flag": low_confidence_flag
                }
            )

        print("6 - Prediction logged to database", flush=True)

    except Exception as e:
        print("Database logging error:", str(e), flush=True)

    # Return response
    print("7 - Returning JSON", flush=True)

    return jsonify({
        "success": True,
        "prediction": prediction,
        "confidence": confidence,
        "summary": generate_summary(prediction),
        "explanation": explanation,
        "recommendations": [
            "Increase class attendance.",
            "Complete all assessments.",
            "Improve Moodle participation.",
            "Meet with your lecturer."
        ]
    }), 200


# Chatbot
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()

    response = chat_with_student(
        question=data["question"],
        prediction=data["prediction"],
        student=data["student"],
        conversation=data["conversation"]
    )

    return jsonify({
        "response": response
    })


# 404 error handling
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "message": "Endpoint not found"
    }), 404


# 500 error handling
@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({
        "success": False,
        "message": "Internal server error"
    }), 500


# Start application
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