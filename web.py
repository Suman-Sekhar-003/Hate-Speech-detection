import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

DTC_model = joblib.load("DTC_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):

    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'\@\w+|\#', '', text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

st.title("Twitter Sentiment Analysis")
st.write("Enter a tweet to classify it as Hate Speech or Not Hate Speech.")

user_input = st.text_area("Enter Tweet:", "")

if st.button("Predict"):
    if user_input.strip() != "":
        cleaned_text = clean_text(user_input)
        transformed_text = vectorizer.transform([cleaned_text])
        prediction = DTC_model.predict(transformed_text)[0]
        try:
            probability = DTC_model.predict_proba(transformed_text)[0]
            confidence = probability[prediction]
        except:
            confidence = None

        
        st.title(f"Prediction: **{prediction}**")
        
        if confidence is not None:
            st.write(f"Confidence: {confidence:.2%}")
        
        with st.expander("Debug Info"):
            st.write(f"Original text: {user_input}")
            st.write(f"Cleaned text: {cleaned_text}")
            st.write(f"Text length: {len(cleaned_text)} characters")
            st.write(f"Prediction value: {prediction}")
    else:
        st.warning("Please enter a tweet.")
