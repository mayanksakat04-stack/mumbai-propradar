import streamlit as st
import pandas as pd
import joblib
import urllib.parse
from sqlalchemy import create_engine
import os
from dotenv import load_dotenv
st.set_page_config(page_title="Mumbai PropRadar MVP", layout="wide")
st.title("🏙️ Mumbai PropRadar - Valuation Engine")

# 1. Load the compiled machine learning model and encoding artifacts
@st.cache_resource
def load_ml_artifacts():
    # Loads the dict containing model, mapping dict, and fallback score
    return joblib.load('mumbai_prop_model_v1.pkl')

artifacts = load_ml_artifacts()
model = artifacts['model']
locality_mapping = artifacts['locality_mapping']
global_fallback = artifacts['global_fallback']



# The API URL you found

# Load variables from .env
load_dotenv()

# Retrieve credentials
DB_PASSWORD = os.getenv("DB_PASSWORD")

# 2. Establish Secure Database Engine for Frontend Data View
def load_dashboard_data():
    safe_password = urllib.parse.quote_plus(DB_PASSWORD)
    engine = create_engine(f"postgresql+psycopg2://postgres:{safe_password}@localhost:5432/postgres")
    
    # ADD 'title' BACK HERE into the database selection string!
    query = """
        SELECT title, price_numeric, area_sqft, locality, dist_to_rail_km, dist_to_highway_km 
        FROM staging_properties -- reading from the main table ensures title is there
        WHERE price_numeric IS NOT NULL 
          AND area_sqft >= 200;
    """
    return pd.read_sql(query, engine)

try:
    df_display = load_dashboard_data()
    
    # --- UI Layout: Left Column Filters / Right Column Predictions ---
    col_left, col_right = st.columns([1, 2])
    
    with col_left:
        st.header("🔮 AI Valuation Input")
        
        # User dynamic selection elements
        selected_locality = st.selectbox("Select Target Locality", options=sorted(list(locality_mapping.keys())))
        input_area = st.number_input("Property Area (SqFt)", min_value=200, max_value=8000, value=800, step=50)
        input_bhk = st.slider("Select BHK Configuration", min_value=1, max_value=6, value=2)
        input_rail = st.slider("Distance to closest Railway Station (KM)", min_value=0.1, max_value=6.0, value=1.0, step=0.1)
        input_highway = st.slider("Distance to closest Highway Node (KM)", min_value=0.1, max_value=6.0, value=1.5, step=0.1)

        # Execution block for the AI prediction
        if st.button("Calculate Fair-Market Valuation"):
            # A. Extract the unique geographic target encoding for the chosen locality
            encoded_locality_val = locality_mapping.get(selected_locality, global_fallback)
            
            # B. Package input features exactly matching the training columns array structure
            input_features = pd.DataFrame([{
                'area_sqft': float(input_area),
                'bhk': float(input_bhk),
                'dist_to_rail_km': float(input_rail),
                'dist_to_highway_km': float(input_highway),
                'locality_encoded': float(encoded_locality_val)
            }])
            
            # C. Run prediction inference
            predicted_raw_price = model.predict(input_features)[0]
            
            # D. Format output into clean Indian Valuation Terms (Lakhs / Crores)
            if predicted_raw_price >= 10_000_000:
                formatted_price = f"₹{predicted_raw_price / 10_000_000:.2f} Crores"
            else:
                formatted_price = f"₹{predicted_raw_price / 100_000:.2f} Lakhs"
                
            st.success(f"### 🎯 Estimated Fair-Value: {formatted_price}")

    with col_right:
        st.header("📊 Market Baseline View")
        # Filter data display matrix dynamically based on user choices
        filtered_view = df_display[df_display['locality'] == selected_locality]
        st.write(f"Showing active reference records found in **{selected_locality}**:")
        # We organize columns so 'title' appears prominently as the very first column
        display_columns = ['title', 'price_numeric', 'area_sqft', 'dist_to_rail_km', 'dist_to_highway_km']
        st.dataframe(filtered_view[display_columns], width='content', use_container_width=False)

except Exception as e:
    st.error(f"UI Processing Engine stalled: {e}")