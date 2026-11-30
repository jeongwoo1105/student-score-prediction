
import pandas as pd
import joblib

# 1. AI 모델 불러오기
model = joblib.load("best_model_v2.joblib")

# 2. 기존 학생 데이터 불러오기
data = pd.read_csv("StudentPerformanceFactors.csv")

# 3. 기본 학생 정보 설정
student = {}

for column in data.drop("Exam_Score", axis=1).columns:
    if pd.api.types.is_numeric_dtype(data[column]):
        student[column] = data[column].median()
    else:
        student[column] = data[column].mode()[0]

# 4. 비교할 공부 시간 설정
study_hours = [5, 10, 15, 20, 25]

results = []

print("==============================")
print("     공부 시간별 점수 비교")
print("==============================")

# 5. 공부 시간별 예상 점수 계산
for hours in study_hours:

    student["Hours_Studied"] = hours

    input_data = pd.DataFrame([student])

    prediction = model.predict(input_data)[0]

    results.append({
        "공부 시간": hours,
        "예상 시험 점수": round(prediction, 2)
    })

# 6. 결과 출력
print("\n===== 비교 결과 =====")

for result in results:
    print(
        result["공부 시간"], "시간 공부:",
        result["예상 시험 점수"], "점"
    )

# 7. 가장 높은 예측 점수 확인
best_result = max(
    results,
    key=lambda x: x["예상 시험 점수"]
)

print("\n==============================")
print("가장 높은 예상 점수:")
print(best_result["예상 시험 점수"], "점")
print("공부 시간:", best_result["공부 시간"], "시간")
print("==============================")
# 기능 B: 공부 시간에 따른 예상 시험 점수 변화를 비교한다.