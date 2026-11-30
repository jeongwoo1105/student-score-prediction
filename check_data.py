
import pandas as pd

# CSV 데이터 불러오기
data = pd.read_csv("StudentPerformanceFactors.csv")

# 데이터 기본 정보 확인
print("===== 데이터 확인 =====")

print("전체 데이터 개수:", len(data))

print("\n===== 데이터 항목 =====")
print(data.columns.tolist())

print("\n===== 데이터 앞부분 5개 =====")
print(data.head())

print("\n===== 데이터 크기 =====")
print(data.shape)
