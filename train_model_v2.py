
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import r2_score, mean_absolute_error

# 1. 데이터 불러오기
data = pd.read_csv("StudentPerformanceFactors.csv")

X = data.drop("Exam_Score", axis=1)
y = data["Exam_Score"]

# 2. 학습 데이터와 테스트 데이터 나누기
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 숫자와 문자 데이터 구분하기
numeric_features = make_column_selector(dtype_include="number")
categorical_features = make_column_selector(dtype_include="object")

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# 4. AI 모델과 시험할 설정 준비하기
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

parameters = [
    {
        "model": [LinearRegression()]
    },
    {
        "model": [RandomForestRegressor(random_state=42)],
        "model__n_estimators": [200, 400],
        "model__max_depth": [10, 20, None],
        "model__min_samples_leaf": [1, 2]
    },
    {
        "model": [GradientBoostingRegressor(random_state=42)],
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3]
    }
]

# 5. 여러 설정을 자동으로 비교하기
search = GridSearchCV(
    pipeline,
    parameters,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

print("AI 모델 성능 개선 시작!")
search.fit(X_train, y_train)

# 6. 가장 좋은 모델의 성능 확인하기
best_model = search.best_estimator_

predictions = best_model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("\n===== 최종 결과 =====")
print("가장 좋은 모델:", best_model.named_steps["model"])
print("R2 점수:", round(r2, 4))
print("평균 오차:", round(mae, 2))

# 7. 개선된 모델 저장하기
joblib.dump(best_model, "best_model_v2.joblib")

print("\n개선된 모델 저장 완료!")
