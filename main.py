import random
import json
from nltk.corpus import stopwords
import stanza
import re
import joblib
import pdb

# Cargar los datos y el modelo
intents = json.load(open('model/intents.json'))
vectorizer = joblib.load('model/vectorizer.pkl')
model = joblib.load('model/modelo_svm.pkl')
nlp = stanza.Pipeline("es", processors="tokenize,mwt,pos,lemma")
stop_words = set(stopwords.words("spanish"))

def get_class_response(name_class):
    for intent in intents["intents"]:
        if intent["tag"] == name_class:
            return random.choice(intent["responses"])

def predict_class(message):
    X_new = vectorizer.transform([message])

    scores = model.decision_function(X_new)[0]
    max_score = scores.max()
    confianza = max_score

    if confianza < -0.368421052631579:
        return "no_entendido"

    return model.classes_[scores.argmax()]


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^\wáéíóúüñ\s]", "", text)

    doc = nlp(text)
    lemmas = []
    for sentence in doc.sentences:
        for token in sentence.words:
            lemma = token.lemma
            if lemma not in stop_words and lemma.strip() != "":
                lemmas.append(lemma)

    return " ".join(lemmas)

def chat():
    print("Chatbot iniciado. Escribe 'salir' para terminar.")
    while True:
        message = input("Tú: ")
        if message.lower() == "salir":
            print("Chatbot: ¡Hasta luego!")
            break
        
        preprocessed_message = preprocess(message)
        predicted_class = predict_class(preprocessed_message)
        response = get_class_response(predicted_class)
        print(f"Chatbot: {response}")

if __name__ == "__main__":
    chat()
