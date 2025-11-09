import streamlit as st
import joblib

# -----------------------------
# Load Models and Label Encoders
# -----------------------------
model_companion = joblib.load('models/social_context_model.pkl')
model_item = joblib.load('models/item_predict_model.pkl')

le_day = joblib.load('models/label_day.pkl')
le_time = joblib.load('models/label_time.pkl')
le_companion = joblib.load('models/label_companion.pkl')
le_item = joblib.load('models/label_item.pkl')

# -----------------------------
# Streamlit App Interface
# -----------------------------
st.set_page_config(page_title="Expense Tracker ML", page_icon="💸", layout="centered")

st.title("💸 Smart Expense Tracker")
st.write("AI-powered model to predict **who you were with** and **what you spent on** based on your spending pattern.")

# --- User Inputs ---
amount = st.number_input("💰 Enter Amount Spent", min_value=0.0, step=10.0)
day = st.selectbox("📅 Select Day", le_day.classes_)
time = st.selectbox("⏰ Select Time", le_time.classes_)

if st.button("🔮 Predict Expense Details"):
    # --- Encode inputs ---
    day_enc = le_day.transform([day])[0]
    time_enc = le_time.transform([time])[0]

    # --- Predict Companion ---
    X1_new = [[amount, day_enc, time_enc]]
    comp_pred = model_companion.predict(X1_new)[0]
    comp_label = le_companion.inverse_transform([comp_pred])[0]

    # --- Predict Item ---
    X2_new = [[amount, day_enc, time_enc, comp_pred]]
    item_pred = model_item.predict(X2_new)[0]
    item_label = le_item.inverse_transform([item_pred])[0]

    # --- Display Results ---
    st.success("✅ Prediction Complete!")
    st.markdown(f"### 🧍 You were most likely with: **{comp_label}**")
    st.markdown(f"### 🍕 You probably spent on: **{item_label}**")

    # Optional: fun insights
    if comp_label.lower() == "friend":
        st.info("💬 Seems like a social expense!")
    else:
        st.info("💬 Looks like a solo purchase!")

# Footer
st.caption("Built with ❤️ using Streamlit + Scikit-Learn")
