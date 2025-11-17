import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# --- Page Configuration ---
st.set_page_config(page_title="Fake Profile Detector", page_icon="🤖", layout="wide")

# This is the list of *base features* from the CSV.
BASE_FEATURES = [
    'profile pic', 'nums/length username', 'fullname words', 'nums/length fullname',
    'name==username', 'description length', 'external URL', 'private',
    '#posts', '#followers', '#follows'
]

# This is the *final list of features* our model will be trained on.
MODEL_FEATURES = BASE_FEATURES + ['followers_friends_ratio']

# ==============================================================================
# MODEL TRAINING (CACHED)
# ==============================================================================
@st.cache_resource
def load_and_train_models():
    """
    Loads the data, creates the new ratio feature, trains the models
    on all 12 features, and returns the fitted scaler and models.
    This function is cached and runs only once.
    """
    
    # --- 1. Load Data ---
    try:
        data = pd.read_csv('instagram_profiles.csv')
    except FileNotFoundError:
        st.error("FATAL: 'instagram_profiles.csv' not found. Please place the dataset in the same directory as app.py.")
        st.stop()
        
    # --- 2. *Feature Engineering* ---
    data['followers_friends_ratio'] = data['#followers'] / (data['#follows'] + 1)
    
    # --- 3. Prepare Data for Training ---
    X = data[MODEL_FEATURES]
    y = data['fake']
    
    # --- 4. Fit the Scaler ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # --- 5. Define Optimal Parameters (Hardcoded for speed) ---
    best_rf_params = {'max_depth': 20, 'min_samples_leaf': 1, 'n_estimators': 200, 'random_state': 42}
    best_xgb_params = {'learning_rate': 0.1, 'max_depth': 10, 'n_estimators': 200, 'random_state': 42, 'use_label_encoder': False, 'eval_metric': 'logloss'}

    # --- 6. Train Models on *Full* 12-Feature Dataset ---
    st.text("Training models on first app load... Please wait.")
    
    rf_model = RandomForestClassifier(**best_rf_params)
    rf_model.fit(X_scaled, y)
    
    xgb_model = XGBClassifier(**best_xgb_params)
    xgb_model.fit(X_scaled, y)
    
    st.text("Models trained and cached successfully!")
    
    return scaler, rf_model, xgb_model

# ==============================================================================
# HELPER FUNCTIONS FOR PREDICTION
# ==============================================================================

def calculate_features(username, full_name, description, followers, follows):
    """Calculates all the derived features from the raw user inputs."""
    
    # Handle potential division by zero if username or full_name is empty
    len_username = len(username) if len(username) > 0 else 1
    len_full_name = len(full_name) if len(full_name) > 0 else 1

    nums_len_username = sum(c.isdigit() for c in username) / len_username
    fullname_words = len(full_name.split())
    nums_len_fullname = sum(c.isdigit() for c in full_name) / len_full_name
    name_eq_username = 1 if username == full_name else 0
    description_length = len(description)
    followers_friends_ratio = followers / (follows + 1)
    
    return [
        nums_len_username,
        fullname_words,
        nums_len_fullname,
        name_eq_username,
        description_length,
        followers_friends_ratio
    ]

# ==============================================================================
# STREAMLIT APP INTERFACE
# ==============================================================================

# --- 1. Load Models & Title ---
scaler, rf_model, xgb_model = load_and_train_models()

st.title("Fake Instagram Profile Detector")
st.write("This app predicts if a profile is **Genuine** or **Fake**. It intelligently calculates all necessary ratios and lengths from the simple inputs you provide.")

# --- 2. Create Sidebar for User Input ---
st.sidebar.header("Enter Profile's Base Features:")

def yes_no_input(label, key):
    option = st.sidebar.selectbox(label, ('Yes', 'No'), key=key)
    return 1 if option == 'Yes' else 0

# --- Collect 9 *simple* features from the user ---
username = st.sidebar.text_input("Username", "instagram_user", key='username')
full_name = st.sidebar.text_input("Full Name", "Instagram User", key='full_name')
description = st.sidebar.text_area("Profile Description", "This is my profile!", key='description')

profile_pic = yes_no_input("Has Profile Picture?", 'profile_pic')
external_url = yes_no_input("Has an External URL in bio?", 'external_url')
private = yes_no_input("Is the Account Private?", 'private')

posts = st.sidebar.number_input("# Posts", min_value=0, step=1, value=10, key='posts')
followers = st.sidebar.number_input("# Followers", min_value=0, step=1, value=100, key='followers')
follows = st.sidebar.number_input("# Follows", min_value=0, step=1, value=100, key='follows')


# --- 3. Prediction Logic ---
if st.sidebar.button("Classify Profile", type="primary"):
    
    # --- 3.1. *Calculate* the derived features internally ---
    (
        nums_len_username,
        fullname_words,
        nums_len_fullname,
        name_eq_username,
        description_length,
        followers_friends_ratio
    ) = calculate_features(username, full_name, description, followers, follows)
    
    # --- 3.2. Create the 12-feature input array in the *exact* model order ---
    user_input = np.array([[
        profile_pic, nums_len_username, fullname_words, nums_len_fullname,
        name_eq_username, description_length, external_url, private,
        posts, followers, follows, 
        followers_friends_ratio  # The 12th feature
    ]])
    
    # --- 3.3. Scale the 12-feature input ---
    input_scaled = scaler.transform(user_input)
    
    # --- 3.4. Get probabilities from both models ---
    prob_rf = rf_model.predict_proba(input_scaled)[:, 1]
    prob_xgb = xgb_model.predict_proba(input_scaled)[:, 1]
    
    # --- 3.5. Calculate hybrid probability (average) ---
    prob_hybrid = (prob_rf[0] + xgb_model.predict_proba(input_scaled)[0, 1]) / 2.0
    
    # --- 3.6. Make final prediction ---
    prediction = 1 if prob_hybrid > 0.5 else 0

    # --- 4. Display Results ---
    st.subheader("Prediction Result")
    
    if prediction == 1:
        st.error(f"**Result: FAKE Profile** (Confidence: {prob_hybrid:.2%})")
        st.image("https://placehold.co/600x300/f44336/ffffff?text=FAKE+PROFILE", caption="This profile shows strong characteristics of a fake account.")
    else:
        st.success(f"**Result: GENUINE Profile** (Confidence: {(1-prob_hybrid):.2%})")
        st.image("https://placehold.co/600x300/4caf50/ffffff?text=GENUINE+PROFILE", caption="This profile shows strong characteristics of a genuine account.")

    # Confidence bar
    st.progress(prob_hybrid)
    st.markdown(f"**Fake Probability Score:** `{prob_hybrid:.4f}`")
    st.caption("A score closer to 1.0 indicates a high likelihood of being FAKE.")

    # Expander to show "under the hood" calculations
    with st.expander("Show Calculated Features & Model Details"):
        st.subheader("Internally Calculated Features:")
        calculated_data = {
            'Feature': [
                'nums/length username', 'fullname words', 'nums/length fullname',
                'name==username', 'description length', 'followers_friends_ratio'
            ],
            'Value': [
                f"{nums_len_username:.4f}", f"{fullname_words}", f"{nums_len_fullname:.4f}",
                f"{name_eq_username}", f"{description_length}", f"{followers_friends_ratio:.4f}"
            ]
        }
        st.dataframe(pd.DataFrame(calculated_data), use_container_width=True)
        
        st.subheader("Model Predictions:")
        st.markdown(f"- **Random Forest Prediction:** `{prob_rf[0]:.4f}`")
        st.markdown(f"- **XGBoost Prediction:** `{prob_xgb[0]:.4f}`")
        st.markdown(f"- **Hybrid (Average) Score:** `{prob_hybrid:.4f}`")