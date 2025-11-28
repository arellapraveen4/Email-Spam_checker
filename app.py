from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

import re
import numpy as np
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# ----------------------------------------------------
# Settings
# ----------------------------------------------------
MODEL_PATH = "spam_lstm_model_tf"      # new SavedModel folder
# MODEL_PATH = "spam_lstm_model.h5"    # if you want: old H5 fallback
TOKENIZER_PATH = "tokenizer.pkl"
MAX_LEN = 200

app = FastAPI(title="Spam Detector (LSTM)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ----------------------------------------------------
# NLTK setup
# ----------------------------------------------------
try:
    STOPWORDS = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    STOPWORDS = set(stopwords.words("english"))

ps = PorterStemmer()

# ----------------------------------------------------
# Load Model + Tokenizer
# ----------------------------------------------------
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)
print("[INFO] Model loaded.")

print("[INFO] Loading tokenizer...")
tokenizer = pickle.load(open(TOKENIZER_PATH, "rb"))
print("[INFO] Tokenizer loaded.")

# ----------------------------------------------------
# Text Clean + Encode (MUST match training)
# ----------------------------------------------------
def clean_text(text: str):
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in STOPWORDS]
    return " ".join(words)

def encode(text: str):
    seq = tokenizer.texts_to_sequences([text])
    return pad_sequences(seq, maxlen=MAX_LEN)

# ----------------------------------------------------
# Routes
# ----------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def api_predict(data: dict):
    txt = data.get("message", "").strip()

    if not txt:
        return JSONResponse({"error": "Message is required."}, status_code=400)

    clean = clean_text(txt)
    padded = encode(clean)

    prob = float(model.predict(padded)[0][0])
    label = "SPAM" if prob > 0.5 else "HAM"

    return {"prediction": label, "probability": prob}

@app.post("/predict_form", response_class=HTMLResponse)
async def predict_form(request: Request, message: str = Form(...)):
    clean = clean_text(message)
    padded = encode(clean)
    prob = float(model.predict(padded)[0][0])
    label = "SPAM" if prob > 0.5 else "HAM"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "message": message,
            "prediction": label,
            "probability": prob
        }
    )
