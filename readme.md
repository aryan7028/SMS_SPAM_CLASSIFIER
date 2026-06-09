# SMS Spam Classifier

An end-to-end Machine Learning project that classifies SMS messages as **Spam** or **Not Spam (Ham)** using Natural Language Processing (NLP) techniques and the Multinomial Naive Bayes algorithm.

## Features

* Detects spam and legitimate SMS messages
* Text preprocessing using:

  * Lowercasing
  * Tokenization
  * Stopword removal
  * Punctuation removal
  * Stemming
* Feature extraction using TF-IDF Vectorization
* Machine Learning model trained using Multinomial Naive Bayes
* Interactive web application built with Streamlit
* Real-time spam prediction for custom SMS messages

## Tech Stack

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* Streamlit
* Pickle

## Machine Learning Pipeline

1. Data Cleaning and Preprocessing
2. Text Tokenization
3. Stopword and Punctuation Removal
4. Stemming using Porter Stemmer
5. TF-IDF Vectorization
6. Model Training using Multinomial Naive Bayes
7. Model Evaluation
8. Deployment with Streamlit

## Results

The model was trained on a publicly available SMS Spam Collection dataset and achieved strong performance using TF-IDF features and Multinomial Naive Bayes.
Accuracy Score = 0.97 with Precison = 1

## Project Structure

* `app.py` – Streamlit web application
* `model.pkl` – Trained Multinomial Naive Bayes model
* `vectorizer.pkl` – TF-IDF vectorizer
* `sms-spam-classifier.ipynb` – Data analysis, preprocessing, training, and evaluation
* `requirements.txt` – Project dependencies

## Future Improvements

* Add prediction confidence scores
* Support multilingual spam detection
* Experiment with advanced models such as Logistic Regression, SVM, XGBoost, and Transformer-based models
* Deploy on cloud platforms such as Streamlit Cloud, Render, or Hugging Face Spaces

## Author

Aryan Gaikwad
