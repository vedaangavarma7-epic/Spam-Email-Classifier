# Spam Email Classifier

## About the Project

This is a small machine learning project I developed
during my AI and Machine Learning internship.

The application checks whether a given text message
is likely to be spam or a normal message.

## Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn

## How It Works

I used TF-IDF to convert text messages into numerical
features. A Multinomial Naive Bayes classifier is then
used to classify the message.

The application also displays a spam score to help
understand the prediction.

## How to Run

1. Install Python.
2. Open the project folder in the terminal.
3. Install the required libraries:

   pip install -r requirements.txt

4. Run the application:

   python -m streamlit run app.py

## What I Learned

- Basics of Natural Language Processing.
- Text preprocessing and TF-IDF.
- Naive Bayes classification.
- Building an interactive application using Streamlit.

## Note

This is an educational project using a small sample
dataset. Its predictions are not guaranteed to be
accurate for real-world emails.