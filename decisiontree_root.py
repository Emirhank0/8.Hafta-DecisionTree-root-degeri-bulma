import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Veri seti
data = {
    "gelir": [32000, 45000, 58000, 62000, 29000, 70000, 52000, 81000, 47000, 90000,
              61000, 38000, 55000, 73000, 34000, 68000, 49000, 76000, 43000, 64000,
              57000, 36000, 85000, 51000],
    "yas": [22, 25, 27, 30, 21, 35, 28, 40, 26, 45,
            31, 24, 29, 38, 23, 34, 27, 39, 25, 33,
            30, 22, 42, 28],
    "mevcut_borc": [18000, 12000, 10000, 9000, 15000, 8000, 14000, 5000, 11000, 4000,
                    9500, 17000, 13000, 6000, 16000, 7000, 12500, 5500, 14500, 8500,
                    10000, 17500, 4500, 13500],
    "kredi_puani": [480, 520, 610, 640, 450, 700, 590, 760, 560, 790,
                    650, 500, 600, 720, 490, 690, 570, 740, 530, 660,
                    620, 470, 780, 585],
    "sonuc": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1,
              1, 0, 1, 1, 0, 1, 0, 1, 0, 1,
              1, 0, 1, 0]
}

df = pd.DataFrame(data)

# 2. X ve y ayrımı
X = df[["gelir", "yas", "mevcut_borc", "kredi_puani"]]
y = df["sonuc"]

# 3. Eğitim-test ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Decision Tree modeli
dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_model.fit(X_train, y_train)

# 5. Tahmin
dt_pred = dt_model.predict(X_test)

# 6. Ağacı metin olarak gösterme
print(export_text(dt_model, feature_names=["gelir", "yas", "mevcut_borc", "kredi_puani"]))

# 7. Root bilgisini alma
root_feature_index = dt_model.tree_.feature[0]
root_feature_name = X.columns[root_feature_index]
root_threshold = dt_model.tree_.threshold[0]

print("Root özellik:", root_feature_name)
print("Root eşik değeri:", root_threshold)
print("Test doğruluğu:", dt_model.score(X_test, y_test))
