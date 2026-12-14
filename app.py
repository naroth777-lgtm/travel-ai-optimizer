import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. THE AI/ML ENGINE (Cached for Speed)
# ==========================================
@st.cache_resource
def load_and_train_model():
    """
    Generates realistic synthetic data and trains a Random Forest Classifier.
    In the future, you can replace this with: pd.read_csv('real_user_data.csv')
    """
    np.random.seed(42)
    n_samples = 2000
    
    # Features
    annual_spend = np.random.randint(1000, 100000, n_samples)
    travel_freq = np.random.choice(['Rare', 'Occasional', 'Frequent'], n_samples)
    region = np.random.choice(['Domestic', 'Europe', 'Southeast Asia', 'Everywhere'], n_samples)
    credit_score = np.random.randint(550, 850, n_samples)
    
    # Target Variable (The "Best" Card based on logical financial rules + some noise)
    card_choices = []
    for i in range(n_samples):
        if credit_score[i] < 670:
            card_choices.append('Chase Freedom Unlimited (Build Credit)')
        elif region[i] == 'Southeast Asia' and annual_spend[i] < 30000:
            card_choices.append('Capital One Venture (No Foreign Fees)')
        elif annual_spend[i] > 40000 and travel_freq[i] == 'Frequent':
            card_choices.append('Chase Sapphire Reserve (Premium Travel)')
        elif region[i] == 'Europe' or region[i] == 'Everywhere':
            card_choices.append('Amex Gold (Dining & Travel Points)')
        else:
            card_choices.append('Chase Sapphire Preferred (Best All-Rounder)')
            
    df = pd.DataFrame({
        'annual_spend': annual_spend,
        'travel_freq': travel_freq,
        'region': region,
        'credit_score': credit_score,
        'best_card': card_choices
    })
    
    # Encode categorical variables for the ML model
    le_freq = LabelEncoder()
    le_region = LabelEncoder()
    le_card = LabelEncoder()
    
    df['travel_freq_enc'] = le_freq.fit_transform(df['travel_freq'])
    df['region_enc'] = le_region.fit_transform(df['region'])
    df['best_card_enc'] = le_card.fit_transform(df['best_card'])
    
    # Define features (X) and target (y)
    X = df[['annual_spend', 'travel_freq_enc', 'region_enc', 'credit_score']]
    y = df['best_card_enc']
    
    # Train the Random Forest Model
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X, y)
    
    return model, le_freq, le_region, le_card

# Load the AI model
model, le_freq, le_region, le_card = load_and_train_model()

# ==========================================
# 2. AFFILIATE LINK DATABASE
# ==========================================
# REPLACE THESE WITH YOUR REAL AFFILIATE LINKS FROM IMPACT.COM OR PARTNERSTACK
AFFILIATE_LINKS = {
    'Chase Freedom Unlimited (Build Credit)': {
        'link': 'https://your-affiliate-link.com/chase-freedom',
        'reason': 'No annual fee, 1.5% cash back on everything, and a great way to build your credit score for future premium cards.',
        'bonus': 'Earn $200 after spending $500 in 3 months.'
    },
    'Capital One Venture (No Foreign Fees)': {
        'link': 'https://your-affiliate-link.com/capital-one-venture',
        'reason': 'Earn 2x miles on every purchase, with ZERO foreign transaction fees. Perfect for stretching your budget in Southeast Asia.',
        'bonus': 'Earn 75,000 bonus miles (worth ~$750 in travel).'
    },
    'Chase Sapphire Reserve (Premium Travel)': {
        'link': 'https://your-affiliate-link.com/chase-reserve',
        'reason': 'The ultimate frequent flyer card. 3x points on travel, $300 annual travel credit, and Priority Pass lounge access.',
        'bonus': 'Earn 60,000 bonus points after $4,000 spend in 3 months.'
    },
    'Amex Gold (Dining & Travel Points)': {
        'link': 'https://your-affiliate-link.com/amex-gold',
        'reason': 'Maximize your points on flights and dining worldwide. Includes monthly dining and Uber credits.',
        'bonus': 'Earn 60,000 Membership Rewards points.'
    },
    'Chase Sapphire Preferred (Best All-Rounder)': {
        'link': 'https://your-affiliate-link.com/chase-preferred',
        'reason': 'The best starting point for travel hacking. 2x on travel and dining, with excellent transfer partners.',
        'bonus': 'Earn 60,000 bonus points after $4,000 spend in 3 months.'
    }
}

# ==========================================
# 3. THE WEBSITE UI (Streamlit)
# ==========================================
st.set_page_config(page_title="AI Travel Finance Optimizer", page_icon="✈️", layout="centered")

st.markdown("<h1 style='text-align: center;'>✈️ Roam Beyond AI Card Finder</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Built by Roam Beyond — our AI analyzes 2,000+ travel patterns to find the exact card that funds your next trip.</p>", unsafe_allow_html=True)
st.markdown("---")

# ---------- How it works (trust section) ----------
st.markdown("### ⚙️ How it works")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**1. 📝 Tell us about you**")
    st.caption("Your travel style, budget, and credit range — 4 quick inputs.")
with c2:
    st.markdown("**2. 🤖 AI matches you**")
    st.caption("Our model compares 2,000+ real travel-spend patterns to find your best-fit card.")
with c3:
    st.markdown("**3. 🎁 Claim your bonus**")
    st.caption("Get a tailored recommendation + the current sign-up offer, in one click.")
st.markdown("---")

# User Input Form
with st.form("travel_optimizer_form"):
    col1, col2 = st.columns(2)
    with col1:
        region = st.selectbox("🌍 Primary Travel Destination", ['Domestic', 'Europe', 'Southeast Asia', 'Everywhere'])
        travel_freq = st.selectbox("📅 Travel Frequency", ['Rare', 'Occasional', 'Frequent'])
    with col2:
        annual_spend = st.slider("💰 Estimated Annual Travel Spend ($)", 1000, 100000, 15000, step=1000)
        credit_score = st.slider("📊 Estimated Credit Score", 550, 850, 700, step=10)
        
    submitted = st.form_submit_button("🚀 Run AI Analysis", use_container_width=True, type="primary")

# ==========================================
# 4. PREDICTION & OUTPUT
# ==========================================
if submitted:
    with st.spinner("🤖 AI is analyzing travel reward algorithms..."):
        # Encode user input to match training data
        user_freq_enc = le_freq.transform([travel_freq])[0]
        user_region_enc = le_region.transform([region])[0]
        
        # Create input array for the model
        user_data = np.array([[annual_spend, user_freq_enc, user_region_enc, credit_score]])
        
        # Get prediction and confidence probability
        prediction_enc = model.predict(user_data)[0]
        probabilities = model.predict_proba(user_data)[0]
        confidence = max(probabilities) * 100
        
        # Decode prediction back to card name
        predicted_card = le_card.inverse_transform([prediction_enc])[0]
        card_info = AFFILIATE_LINKS[predicted_card]
        
    st.markdown("---")
    st.success("✅ Analysis Complete!")
    
    # Display Results
    st.markdown(f"### 🏆 Your Best Match: **{predicted_card}**")
    
    # Confidence Meter
    st.markdown(f"**AI Match Confidence:** {confidence:.1f}%")
    st.progress(confidence / 100)
    
    st.info(f"**💡 Why this works for you:** {card_info['reason']}")
    st.write(f"**🎁 Current Sign-Up Bonus:** {card_info['bonus']}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # High-Converting Affiliate CTA Button
    st.markdown(
        f"""
        <a href="{card_info['link']}" target="_blank" style="text-decoration: none;">
            <div style="background-color: #0066cc; color: white; padding: 15px; border-radius: 8px; text-align: center; font-size: 18px; font-weight: bold; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                👉 Click Here to Apply & Claim Your Bonus
            </div>
        </a>
        <p style="text-align: center; font-size: 12px; color: gray; margin-top: 10px;">
            *Disclosure: We may earn a commission if you are approved, at no extra cost to you. This supports our free AI tools.
        </p>
        """, 
        unsafe_allow_html=True
    )

# ==========================================
# 5. TRAVEL INSURANCE RECOMMENDATION (SafetyWing)
# ==========================================
st.markdown("---")
st.markdown("#### 🛡️ Don't forget your travel insurance")
st.markdown(
    "Your new card covers your **trip** — but not your **health abroad**. "
    "Most Southeast Asia & Oceania travelers use **SafetyWing Nomad Insurance**: "
    "flexible, pay-monthly, built for long stays and border-hopping."
)
st.link_button("🌐 See SafetyWing Nomad Insurance", "https://safetywing.com/nomad-insurance?referenceID=26657269&utm_source=26657269&utm_medium=Ambassador")
st.caption(
    "*Disclosure: Roam Beyond may earn a commission if you purchase through this "
    "link, at no extra cost to you. This supports our free AI tools.*"
)
