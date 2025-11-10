# love_predictor_v2.py 💔
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings("ignore")

print("Initializing Love Prediction Model v2.0 🚀")

# Simulated dataset — because real feelings are hard to label 😅
data = pd.DataFrame({
    "eye_contact": np.random.randint(0, 2, 50),
    "text_frequency": np.random.randint(0, 10, 50),
    "response_time": np.random.randint(1, 60, 50),
    "emoji_usage": np.random.randint(0, 5, 50),
    "likes_your_posts": np.random.randint(0, 2, 50),
    "mood": np.random.choice(["happy", "neutral", "confused"], 50),
    "feeling": np.random.choice(["likes_me", "friend_zone"], 50)
})

# Encode categorical feature
le = LabelEncoder()
data["mood_encoded"] = le.fit_transform(data["mood"])
data["target"] = (data["feeling"] == "likes_me").astype(int)

# Prepare features and labels
X = data[["eye_contact", "text_frequency", "response_time", "emoji_usage", "likes_your_posts", "mood_encoded"]]
y = data["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model trained successfully ✅ Accuracy: {accuracy*100:.2f}%")
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("Classification Report:\n", classification_report(y_test, predictions))

# Attempt to predict latest behavior sample
latest_data = np.array([[1, 3, 12, 2, 1, 2]])  # sample input
prediction = model.predict(latest_data)

if prediction[0] == 1:
    
    raise RuntimeError("Model too confused to predict feelings 😵‍💫")
else:
   print("Result: She probably likes you ❤️")
