
import pandas as pd
import joblib

# 1. 학습된 AI 모델 불러오기
model = joblib.load("best_model_v2.joblib")

# 2. 기존 학생 데이터 불러오기
data = pd.read_csv("StudentPerformanceFactors.csv")

# 3. 기본 학생 정보 만들기
student = {}

for column in data.drop("Exam_Score", axis=1).columns:
    if pd.api.types.is_numeric_dtype(data[column]):
        student[column] = data[column].median()
    else:
        student[column] = data[column].mode()[0]

# 4. 사용자에게 정보 입력받기
print("==============================")
print("   학생 시험 점수 예측 프로그램")
print("==============================")

hours = float(input("일주일 공부 시간: "))
attendance = float(input("출석률 (0~100): "))
sleep = float(input("하루 평균 수면 시간: "))
previous = float(input("이전 시험 점수: "))
tutoring = float(input("과외 수업 횟수: "))

# 5. 입력한 정보 반영하기
student["Hours_Studied"] = hours
student["Attendance"] = attendance
student["Sleep_Hours"] = sleep
student["Previous_Scores"] = previous
student["Tutoring_Sessions"] = tutoring

# 6. AI에게 시험 점수 예측시키기
input_data = pd.DataFrame([student])
prediction = model.predict(input_data)[0]

# 7. 결과 출력하기
print("\n==============================")
print("          예측 결과")
print("==============================")

print("예상 시험 점수:", round(prediction, 2), "점")

print("==============================")
print("※ 나머지 학생 조건은 데이터의 대표값으로 설정했습니다.")
print("※ AI의 예측 결과이며 실제 점수와 다를 수 있습니다.")
# 기능 A: 사용자가 입력한 학습 정보를 바탕으로 예상 시험 점수를 계산한다.