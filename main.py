import joblib

# --- Load Models and Label Encoders ---
model_companion = joblib.load('models/social_context_model.pkl')
model_item = joblib.load('models/item_predict_model.pkl')

le_day = joblib.load('models/label_day.pkl')
le_time = joblib.load('models/label_time.pkl')
le_companion = joblib.load('models/label_companion.pkl')
le_item = joblib.load('models/label_item.pkl')

# --- Take User Input ---
amount = float(input("💰 Enter amount spent: "))
day = input("📅 Enter day (e.g., Monday): ").title()
time = input("⏰ Enter time (e.g., 15:00): ")

# --- Encode Day & Time using saved encoders ---
try:
    day_enc = le_day.transform([day])[0]
except:
    print(f"⚠️ '{day}' not found in training data, using default encoding.")
    day_enc = 0

try:
    time_enc = le_time.transform([time])[0]
except:
    print(f"⚠️ '{time}' not found in training data, using default encoding.")
    time_enc = 0

# --- Predict Companion (Alone/Friend) ---
X1_new = [[amount, day_enc, time_enc]]
comp_pred = model_companion.predict(X1_new)[0]
comp_label = le_companion.inverse_transform([comp_pred])[0]

# --- Predict Item (Coffee, Dinner, etc.) ---
X2_new = [[amount, day_enc, time_enc, comp_pred]]
item_pred = model_item.predict(X2_new)[0]
item_label = le_item.inverse_transform([item_pred])[0]

# --- Display Results ---
print("\n🧠 Model Predictions:")
print(f"   🧍 Companion: {comp_label}")
print(f"   🍕 Predicted Item: {item_label}")
