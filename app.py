import streamlit as st
import joblib


model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")
st.title("💬 Sentiment Analysis App")
st.write("Enter any review below to see if it's **Positive**, **Negative**, or **Neutral**.")

user_input = st.text_area("✍️ Write your review here:", height=120)

if st.button("Analyze Sentiment"):
    if user_input.strip():
        # Vectorize input
        X_input = vectorizer.transform([user_input])
        prediction = model.predict(X_input)[0]

        # Display result
        if prediction == "Positive":
            st.success("🌟 Sentiment: **Positive** 😊")
        elif prediction == "Negative":
            st.error("💢 Sentiment: **Negative** 😠")
        else:
            st.info("😐 Sentiment: **Neutral** 😐")
    else:
        st.warning("Please enter some text to analyze!")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and scikit-learn")
