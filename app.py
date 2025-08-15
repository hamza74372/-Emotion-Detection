from flask import Flask, render_template, request
import pickle
import re
import string
import numpy as np

# --------------------------
# Load Model, Vectorizer, Label Encoder
# --------------------------
with open('emotion_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# --------------------------
# Text Preprocessing
# --------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    return text

def predict_emotion(text):
    text_clean = clean_text(text)
    vector = tfidf.transform([text_clean])
    pred_label_encoded = model.predict(vector)[0]
    pred_label = le.inverse_transform([pred_label_encoded])[0]
    pred_prob = model.predict_proba(vector)[0]
    prob_dict = dict(zip(le.classes_, pred_prob))
    return pred_label, prob_dict

# --------------------------
# Flask App
# --------------------------
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = ''
    probs = {}
    if request.method == 'POST':
        user_input = request.form['text']
        prediction, probs = predict_emotion(user_input)
    return render_template('index.html', prediction=prediction, probs=probs)

if __name__ == "__main__":
    app.run(debug=True)
