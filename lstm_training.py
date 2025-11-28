import pandas as pd
import numpy as np
import re
import nltk
import pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------
# 0. NLTK Downloads
# ----------------------------------------------------
nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))
ps = PorterStemmer()

# ----------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------
print("[INFO] Loading dataset...")
df = pd.read_csv("sms_dataset.csv", encoding="latin-1")
df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])
df = df.rename(columns={"v1": "Category", "v2": "Message"})

# ----------------------------------------------------
# 2. Balance Dataset
# ----------------------------------------------------
print("[INFO] Balancing dataset...")
spam = df[df["Category"] == "spam"]
ham = df[df["Category"] == "ham"].sample(len(spam), random_state=42)

df_balanced = pd.concat([spam, ham], axis=0).sample(frac=1).reset_index(drop=True)
df_balanced["Label"] = df_balanced["Category"].map({"ham": 0, "spam": 1})

# ----------------------------------------------------
# 3. Clean Text
# ----------------------------------------------------
def clean_text(text):
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.lower()
    words = [ps.stem(w) for w in text.split() if w not in STOPWORDS]
    return " ".join(words)

print("[INFO] Cleaning text...")
df_balanced["Clean"] = df_balanced["Message"].apply(clean_text)

# ----------------------------------------------------
# 4. Tokenizer + Sequences
# ----------------------------------------------------
MAX_WORDS = 10000
MAX_LEN = 200

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(df_balanced["Clean"])

X = tokenizer.texts_to_sequences(df_balanced["Clean"])
X = pad_sequences(X, maxlen=MAX_LEN)

y = df_balanced["Label"].values

# ----------------------------------------------------
# 5. Train-Test Split
# ----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------
# 6. Build LSTM Model
# ----------------------------------------------------
print("[INFO] Building LSTM model...")

model = Sequential([
    Embedding(MAX_WORDS, 64, input_length=MAX_LEN),
    LSTM(64),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# ----------------------------------------------------
# 7. Train Model
# ----------------------------------------------------
print("[INFO] Training started...")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# ----------------------------------------------------
# 8. Evaluate Model
# ----------------------------------------------------
print("[INFO] Evaluating model...")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ----------------------------------------------------
# 9. Save Model + Tokenizer
# ----------------------------------------------------
print("[INFO] Saving model...")

# Save old .h5 format
model.save("spam_lstm_model.h5")

# Save new SavedModel format (recommended)
model.save("spam_lstm_model_tf")

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("[SUCCESS] Model and tokenizer saved successfully!")
