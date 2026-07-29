import streamlit as st
import pandas as pd
import pickle
import nltk
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# Download NLTK Resources
# -----------------------------
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="ML Chatbot",
    page_icon="🤖",
    layout="centered"
)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():

    with open("chatbot_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


model, vectorizer = load_model()

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("chatbot.csv")


df = load_data()

# -----------------------------
# NLP Preprocessing
# -----------------------------
stemmer = PorterStemmer()

stop_words = set(stopwords.words("english"))


def clean_text(text):

    text = text.lower()

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    words = word_tokenize(text)

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# -----------------------------
# Prediction
# -----------------------------
def chatbot_response(user_text):

    cleaned = clean_text(user_text)

    vector = vectorizer.transform([cleaned])

    intent = model.predict(vector)[0]

    try:
        confidence = model.predict_proba(vector).max()
    except:
        confidence = 1.0

    if confidence < 0.40:
        return "Sorry, I couldn't understand your question."

    result = df[df["intent"] == intent]

    if len(result) == 0:
        return "Sorry, no response found."

    return result["response"].iloc[0]

# -----------------------------
# Session State
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# UI
# -----------------------------
st.title("🤖 Machine Learning Chatbot")

st.write(
    "Ask questions about AI, Machine Learning, Python and Data Science."
)

# Display Chat History
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# User Input
user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.write(user_input)

    answer = chatbot_response(user_input)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    with st.chat_message("assistant"):
        st.write(answer)

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.header("About")

    st.write("""
### Technologies Used

- NLP
- TF-IDF Vectorizer
- Logistic Regression
- Scikit-learn
- Streamlit
""")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()