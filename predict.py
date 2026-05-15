import pandas as pd
import joblib

# ============================================
# LOAD MODEL
# ============================================

model = joblib.load("model/house_price_model.pkl")

# ============================================
# SAMPLE NEW HOUSE DATA
# ============================================

new_house = pd.DataFrame({
    "area": [2500],
    "bedrooms": [4],
    "bathrooms": [3],
    "stories": [2],
    "parking": [2],
    "location": ["Downtown"]
})

# ============================================
# MAKE PREDICTION
# ============================================

prediction = model.predict(new_house)

print("\nPredicted House Price:")
print(round(prediction[0], 2))