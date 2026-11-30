
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. 데이터 불러오기
data = pd.read_csv("StudentPerformanceFactors.csv")

# 2. 예측할 정답과 입력 데이터 구분하기
X = data.drop("Exam_Score", axis=1)
y = data["Exam_Score"]

# 3. 학습용 데이터와 시험용 데이터 나누기
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. 숫자 데이터와 문자 데이터 처리하기
numeric_features = make_column_selector(dtype_include="number")
categorical_features = make_column_selector(dtype_include="object")

numeric_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_process, numeric_features),
    ("cat", categorical_process, categorical_features)
])

# 5. 세 가지 AI 알고리즘 준비하기
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

best_score = -float("inf")
best_model = None
best_name = ""

# 6. 각각의 AI 학습 및 성능 비교하기
for name, algorithm in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    print("\n==========================")
    print("모델:", name)
    print("R2 점수:", round(r2, 4))
    print("평균 오차:", round(mae, 2))

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

# 7. 가장 성능이 좋은 모델 저장하기
joblib.dump(best_model, "best_model.joblib")

print("\n==========================")
print("가장 좋은 모델:", best_name)
print("최종 R2 점수:", round(best_score, 4))
print("모델 저장 완료!")
