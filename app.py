import streamlit as st
import pandas as pd
import joblib

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Spotify Churn AI",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. SPOTIFY DARK THEME (CSS) ---
st.markdown("""
    <style>
    /* Dark Background */
    .stApp {
        background-color: #121212;
        color: #FFFFFF;
    }
    
    /* Spotify Green Button */
    div.stButton > button:first-child {
        background-color: #1DB954;
        color: white;
        border-radius: 20px;
        font-weight: bold;
        border: none;
        padding: 10px 24px;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #1ed760;
        color: white;
        border: none;
    }
    
    /* Green Headings */
    h1, h2, h3 { color: #1DB954 !important; }
    
    /* Info Box Style */
    .stAlert { background-color: #282828; color: white; border: 1px solid #1DB954; }
    
    /* Hide Default Streamlit Menus for a cleaner look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# --- 3. LOAD DATA ---
@st.cache_resource
def load_data():
    model = joblib.load('models/churn_model.pkl')
    encoders = joblib.load('models/encoders.pkl')
    return model, encoders

try:
    model, encoders = load_data()
except:
    st.error("Error: Model files not found. Please run 'python src/train_model.py' first!")
    st.stop()

# --- 4. SIDEBAR (LOGO ONLY) ---
with st.sidebar:
    # This centers the logo nicely without any extra text
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("https://upload.wikimedia.org/wikipedia/commons/1/19/Spotify_logo_without_text.svg", width=80)

# --- 5. MAIN PAGE ---
st.title("🎵 Spotify Churn Prediction System")

# Logic Explanation Box
st.info("""
**ℹ️ System Logic:**
* ✅ **Low Churn Risk:** User is likely to buy Premium (Highly Committed).
* ⚠️ **High Churn Risk:** User refuses Premium (Likely to switch to competitors/stay free).
""")

st.markdown("<br>", unsafe_allow_html=True) 

# --- 6. INPUT FORM ---
with st.form("churn_form"):
    st.subheader("📝 Customer Profile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.selectbox("Age Group", ["6-12", "12-20", "20-35", "35-60", "60+"])
        gender = st.selectbox("Gender", ["Male", "Female", "Others"])
        usage = st.selectbox("Usage Duration", ["Less than 6 months", "6 months to 1 year", "1 year to 2 years", "More than 2 years"])

    with col2:
        plan = st.selectbox("Current Plan", ["Free (ad-supported)", "Premium (paid subscription)"])
        content = st.selectbox("Listening Preference", ["Music", "Podcast"])
        genre = st.selectbox("Favorite Genre", ["Melody", "Pop", "Rap", "Rock", "Kpop", "Electronis/Dance", "R&B", "Classical"])

    st.markdown("<br>", unsafe_allow_html=True)
    # The Button
    submitted = st.form_submit_button("ANALYZE CHURN RISK")

# --- 7. PREDICTION LOGIC ---
if submitted:
    # 1. Prepare Data
    row = [age, gender, usage, plan, content, genre]
    columns = ['Age', 'Gender', 'spotify_usage_period', 'spotify_subscription_plan', 'preferred_listening_content', 'fav_music_genre']
    
    encoded_row = []
    for i, col_name in enumerate(columns):
        val = encoders[col_name].transform([row[i]])[0]
        encoded_row.append(val)

    input_data = pd.DataFrame([encoded_row], columns=columns)
    
    # 2. Get Prediction
    prediction_class = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] 

    # 3. Display Results
    st.divider()
    st.subheader("📊 Analysis Results")

    res_col1, res_col2 = st.columns([2, 1])

    with res_col1:
        if prediction_class == 1:
            st.success("✅ **Low Churn Risk**")
            st.write("This user is highly engaged and likely to upgrade/retain.")
        else:
            st.error("⚠️ **High Churn Risk**")
            st.write("This user shows signs of stagnation. Recommended Action: Offer discount.")

    with res_col2:
        st.write("**Retention Probability:**")
        # FIXED: Cast to float to solve the float32 error
        st.progress(float(probability))
        st.caption(f"{probability*100:.1f}% Chance of Retention")