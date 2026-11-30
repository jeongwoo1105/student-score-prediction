
import pandas as pd
import joblib

# 1. AI 모델 불러오기
model = joblib.load("best_model_v2.joblib")

# 2. 학생 데이터 불러오기
data = pd.read_csv("StudentPerformanceFactors.csv")

# 3. 기본 학생 정보 설정
student = {}

for column in data.drop("Exam_Score", axis=1).columns:
    if pd.api.types.is_numeric_dtype(data[column]):
        student[column] = data[column].median()
    else:
        student[column] = data[column].mode()[0]

# 4. 목표 점수와 공부 시간 입력
print("==============================")
print("     목표 점수 달성 확인")
print("==============================")

target = float(input("목표 시험 점수를 입력하세요: "))
hours = float(input("일주일 공부 시간을 입력하세요: "))

# 5. 입력값 적용
student["Hours_Studied"] = hours

# 6. AI 예측
input_data = pd.DataFrame([student])
prediction = model.predict(input_data)[0]

# 7. 목표 달성 여부 확인
print("\n==============================")
print("          분석 결과")
print("==============================")

print("목표 점수:", target, "점")
print("예상 시험 점수:", round(prediction, 2), "점")

if prediction >= target:
    print("\n목표 점수에 도달할 것으로 예측됩니다!")
else:
    print("\n현재 조건에서는 목표 점수에 도달하기 어려울 것으로 예측됩니다.")
    print("목표 점수와 예상 점수의 차이:",
          round(target - prediction, 2), "점")

print("\n※ 나머지 학생 조건은 데이터의 대표값입니다.")
print("※ AI 예측은 실제 시험 결과를 보장하지 않습니다.")
# 기능 C: 목표 시험 점수와 예상 점수를 비교하여 목표 달성 가능성을 확인한다.