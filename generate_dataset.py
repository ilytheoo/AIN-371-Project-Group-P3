"""
Synthetic dataset generator — Student Academic-Risk Prediction
Schema: first_name,last_name,attendance_percentage,test_average,
        assignment_average,moodle_activity,missed_submissions,
        previous_gpa,risk_level

No real student data is used. Names are synthetic (randomly assigned
from common first/last name lists) purely for display purposes in the
report/demo UI — they are NOT used as model input features.
"""

import numpy as np
import pandas as pd

np.random.seed(42)  # reproducible dataset

N_STUDENTS = 500

FIRST_NAMES = ["Thabo", "Aisha", "Jeffrey", "Naledi", "Timothy", "Daniel", "Chloe",
               "Karabo", "Noah", "Zanele", "Ethan", "Lerato", "Mia", "Kagiso",
               "Ava", "Tumelo", "Lucas", "Rethabile", "Sophia", "Jaden",
               "Katlego", "Ryan", "Amahle", "Josh", "Bongiwe", "Neo",
               "Mpho", "Michael", "Zoe", "Sibusiso",
               "Palesa", "James", "Nomvula", "Andrew", "Boitumelo",
               "Kyle", "Refilwe", "Matthew", "Thandeka", "Connor",
               "Alithia", "Brandon", "Laura", "Sean", "Precious",
               "Dylan", "Ntombi", "Warren", "Lindiwe", "Marcus"]
LAST_NAMES = ["Nkosi", "van der Merwe", "Dlamini", "Botha", "Mahlangu",
              "Smith", "Zulu", "Pretorius", "Khumalo", "Naidoo", "Mokoena",
              "Fourie", "Sithole", "Kruger", "Mbeki", "Steyn",
              "Modise", "Venter", "Ngcobo", "Coetzee", "Radebe",
              "Makhado", "Ndlovu", "Le Roux", "Mahaba", "Du Toit",
              "Mahlobo", "Erasmus", "Mudare", "Meyer", "Tshabalala",
              "Bezuidenhout", "Koen", "Oosthuizen", "Skosana", "Labuschagne",
              "Vilakazi", "Marais", "Buthelezi", "Swanepoel", "Mtshali",
              "Roos", "Mabaso", "Grobler", "Zwane", "Chauke",
              "Lorenz", "Viljoen", "Sibiya", "Jansen"]
MODULES = ['INL 371', 'DAL 371', 'MLG 371', 'PMM 371', 'WPR 371', 'DBD 371', 'AIN 371', 'BIN 371', 'SEN 371', 'SAD 371']

def generate_dataset(n=N_STUDENTS):
    # --- Base latent "engagement" factor per student (drives correlation) ---
    # This is not a column in the final dataset — it's what makes the
    # visible features correlate realistically with each other.
    engagement = np.random.beta(a=2, b=2, size=n)  # 0-1, most students mid-range

    # --- Attendance: driven by engagement + noise ---
    attendance = np.clip(
        engagement * 70 + np.random.normal(30, 12, n), 0, 100
    ).round(1)

    # --- Current module: the module the student is currently doing --- 
    current_module = np.random.choice(MODULES, n)

    # --- Moodle activity (logins/week): driven by engagement ---
    moodle_activity = np.clip(
        engagement * 18 + np.random.normal(2, 3, n), 0, 25
    ).round(0).astype(int)

    # --- Test average: driven by engagement + some independent ability noise ---
    ability = np.random.normal(0, 1, n)  # independent "academic ability" factor
    test_average = np.clip(
        50 + engagement * 30 + ability * 8 + np.random.normal(0, 6, n), 0, 100
    ).round(1)

    # --- Assignment average: correlates with test average + engagement ---
    assignment_average = np.clip(
        test_average * 0.6 + engagement * 25 + np.random.normal(5, 6, n), 0, 100
    ).round(1)

    # --- Missed submissions: inversely related to engagement ---
    missed_submissions = np.clip(
        np.round((1 - engagement) * 6 + np.random.poisson(0.5, n)), 0, 8
    ).astype(int)

    # --- Student number as per Belgium Campus student numbers --- 
    student_number = np.random.choice(range(100000, 1000000), size=n, replace=False)

    # --- Missed test days: relates to overall module average ---
    missed_test_days = np.clip(
    np.round((1 - engagement) * 2 + np.random.poisson(0.5, n)), 0, 3).astype(int)

    # --- Module average: based on quiz average, assignment average and missed submissions + test days ---
    module_average = np.clip(
    test_average * 0.40 +
    assignment_average * 0.30 -
    (missed_submissions / 8) * 100 * 0.15 -
    (missed_test_days / 3) * 100 * 0.15, 0, 100
    ) .round(2)

    # --- Risk score (latent, used only to derive the label) ---
    # Weighted combination reflecting realistic relative importance,
    # normalised to roughly 0-1, plus noise so it's not perfectly separable.
    risk_score = ((100 - module_average) / 100 * 0.5 + 
                  (100 - attendance) / 100 * 0.3 + 
                  (1 - moodle_activity / 25) * 0.2)
    risk_score = risk_score + np.random.normal(0, 0.06, n)  # add noise

    risk_level = pd.cut( 
        risk_score, 
        bins=[-np.inf, 0.573, 0.724, np.inf], 
        labels=["Low", "Moderate", "High"] 
    )

    df = pd.DataFrame({
        "first_name": np.random.choice(FIRST_NAMES, n),
        "last_name": np.random.choice(LAST_NAMES, n),
        "attendance_percentage": attendance,
        "test_average": test_average,
        "assignment_average": assignment_average,
        "moodle_activity": moodle_activity,
        "missed_submissions": missed_submissions,
        "student_number": student_number,
        "missed_test_days": missed_test_days,
        "risk_level": risk_level,
        "current_module": current_module,
        "module_average": module_average,
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("synthetic_students.csv", index=False)
    print(df.head(10))
    print()
    print("Class balance:")
    print(df["risk_level"].value_counts())
    print()
    print(f"Saved {len(df)} rows to synthetic_students.csv")

