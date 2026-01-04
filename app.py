from flask import Flask, render_template, request, jsonify
import pickle
import random

app = Flask(__name__, template_folder='.', static_folder='.')

# Load Model
try:
    with open('model_chatbot.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('intents_data.pkl', 'rb') as f:
        intents = pickle.load(f)
except FileNotFoundError:
    print("Model belum dilatih. Jalankan train.py terlebih dahulu.")

def get_response(text):
    # Prediksi Intent
    pred_tag = model.predict([text.lower()])[0]
    
    # Ambil respons acak dari intent yang cocok
    for intent in intents['intents']:
        if intent['tag'] == pred_tag:
            return random.choice(intent['responses'])
    return "Maaf, saya kurang mengerti. Bisa ulangi?"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def get_bot_response():
    userText = request.args.get('msg')
    response = get_response(userText)
    return str(response)

# Bagian ini penting untuk Vercel
if __name__ == "__main__":
    app.run()