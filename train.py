import json
import pickle
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# =========================
# 1. Load Dataset
# =========================
with open('intents.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

X = []
y = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(pattern.lower())
        y.append(intent["tag"])

total_patterns = len(X)
total_intents = len(set(y))

print(f"Jumlah intent : {total_intents}")
print(f"Jumlah pattern: {total_patterns}")

# =========================
# 2. Split Data (80:20 DENGAN STRATIFY)
# =========================
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    print("Warning: Data terlalu sedikit untuk stratify, menggunakan random split biasa.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# =========================
# 3. Model Pipeline
# =========================
model = make_pipeline(
    TfidfVectorizer(),
    LinearSVC(dual="auto")
)

# =========================
# 4. Training
# =========================
print("\nSedang melatih model...")
model.fit(X_train, y_train)
print("Model selesai dilatih!")

# =========================
# 5. Evaluasi
# =========================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print("\n=== Evaluasi Model ===")
print(f"Akurasi: {accuracy:.2f} ({(accuracy*100):.1f}%)")

# =========================
# 6. Plot Confusion Matrix
# =========================
fig, ax = plt.subplots(figsize=(8, 8))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(
    cmap="Blues",
    xticks_rotation=90,
    values_format="d",
    ax=ax 
)

plt.title("Confusion Matrix Chatbot Butik Alyn")
plt.tight_layout() # Agar tulisan tidak terpotong
plt.show()

# =========================
# 7. Simpan Model
# =========================
with open("model_chatbot.pkl", "wb") as f:
    pickle.dump(model, f)

with open("intents_data.pkl", "wb") as f:
    pickle.dump(data, f)

print("\nModel & data berhasil disimpan.")