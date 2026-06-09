import streamlit as st
import pickle
import nltk # type: ignore
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()
nltk.download('stopwords', quiet=True)


tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))
def transform_text(text):
    text = text.lower()
    text = text.split()

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y
    y = []   # <-- use this instead of y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text =y
    y = []
    for i in text:
        y.append(ps.stem(i))
    text = y
    
    return " ".join(text)

st.title("SMS SPAM DETECTOR")

input_sms = st.text_area("Enter The Message")

# 1. Preproess
transformed_sms = transform_text(input_sms)
# 2. Vectorize
vector_input = tfidf.transform([transformed_sms])
# 3. Predict
result = model.predict(vector_input)[0]
button = st.button("Predict")
# 4. Display
if button:
    if result == 1:
        st.error("🚨 SPAM")
    else:
        st.success("✅ NOT SPAM")
