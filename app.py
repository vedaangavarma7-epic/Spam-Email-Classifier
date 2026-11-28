import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Spam Email Classifier", page_icon="📩", layout="centered")
st.title("📩 Spam Email Classifier")
st.caption("A simple NLP project using TF-IDF and Multinomial Naive Bayes.")

# Small, self-contained teaching dataset so the app runs immediately.
data = [
    ("Hey, are we still meeting for lunch today?", "ham"),
    ("Please send me the assignment notes when you can.", "ham"),
    ("Your appointment is confirmed for tomorrow at 10 AM.", "ham"),
    ("Can you call me when you reach home?", "ham"),
    ("The project meeting has moved to 3 PM.", "ham"),
    ("Thanks for helping me with the presentation.", "ham"),
    ("Your order has been shipped and will arrive soon.", "ham"),
    ("Don't forget to bring your notebook to class.", "ham"),
    ("I will be ten minutes late to the office.", "ham"),
    ("Are you free this weekend for a movie?", "ham"),
    ("The lecture recording is available on the portal.", "ham"),
    ("Please review the attached report before Friday.", "ham"),
    ("Happy birthday! Hope you have a wonderful day.", "ham"),
    ("Your bank statement is ready to view in the app.", "ham"),
    ("Let's discuss the internship task after class.", "ham"),
    ("Your electricity bill is due on the 15th.", "ham"),
    ("Congratulations! You have won a free iPhone. Click now!", "spam"),
    ("URGENT: Claim your cash prize today. Reply WIN now!", "spam"),
    ("You have been selected for a guaranteed loan. Apply now.", "spam"),
    ("Win a vacation for FREE. Limited time offer!", "spam"),
    ("Get rich quickly from home. Earn thousands every week.", "spam"),
    ("Claim your exclusive reward by clicking this link.", "spam"),
    ("Lowest insurance rates available. Call now!", "spam"),
    ("You are our lucky winner. Send your details to claim.", "spam"),
    ("FREE entry in our weekly competition. Text WIN to 80000.", "spam"),
    ("Act now! Your account qualifies for a special cash bonus.", "spam"),
    ("Make money fast with no experience required.", "spam"),
    ("Limited offer! Buy now and get 90 percent off.", "spam"),
    ("Your package is waiting. Pay a small fee using this link.", "spam"),
    ("Congratulations, you have won a gift card. Claim here.", "spam"),
    ("Exclusive deal just for you. Subscribe today!", "spam"),
    ("Urgent response required to receive your reward.", "spam"),
]
df = pd.DataFrame(data, columns=["message", "label"])

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("classifier", MultinomialNB())
])
model.fit(df["message"], df["label"])

st.write("Enter a message below and check whether the model considers it spam.")
message = st.text_area("Message to analyze", placeholder="Example: Congratulations! Claim your free prize now...")
if st.button("Check message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        spam_probability = float(probabilities[list(model.classes_).index("spam")])
        if prediction == "spam":
            st.error("🚨 Likely SPAM")
        else:
            st.success("✅ Likely NOT SPAM")
        st.metric("Model spam score", f"{spam_probability:.1%}")

with st.expander("How does this project work?"):
    st.markdown("""
    1. **TF-IDF** converts message text into numerical features.
    2. **Multinomial Naive Bayes** learns patterns from labeled examples.
    3. The trained pipeline predicts whether a new message is spam or ham.

    This is a compact educational demonstration with a small sample dataset.
    For production-level evaluation, train and test on a larger real-world dataset.
    """)
st.caption("Educational demo • Predictions are not guaranteed to be correct.")
