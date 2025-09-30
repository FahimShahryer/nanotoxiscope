import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import requests
from io import StringIO

# Configure page
st.set_page_config(
    page_title="NanoToxiScope",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling and larger fonts
st.markdown("""
<style>
.main-header {
    font-size: 3rem !important;
    text-align: center;
    color: #2E86AB;
    margin-bottom: 10px;
    font-weight: bold;
}
.sub-header {
    font-size: 1.5rem !important;
    text-align: center;
    color: #666;
    margin-bottom: 30px;
}
.input-section {
    font-size: 1.2rem !important;
    text-align: center;
    color: #333;
    margin: 30px 0 20px 0;
    text-decoration: underline;
    font-weight: bold;
}
.stSelectbox label, .stNumberInput label {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #333 !important;
}
.stButton button {
    font-size: 1.2rem !important;
    font-weight: bold !important;
    padding: 0.5rem 2rem !important;
    background-color: #2E86AB !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
}
.result-container {
    background-color: #f0f2f6;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    margin: 20px 0;
    border: 2px solid #ddd;
}
.result-text {
    font-size: 1.5rem !important;
    font-weight: bold !important;
    color: #333;
}
.toxic-result {
    color: #d63031 !important;
    background-color: #ffe6e6 !important;
}
.non-toxic-result {
    color: #00b894 !important;
    background-color: #e6f7f0 !important;
}
.footer {
    text-align: center;
    font-size: 0.9rem;
    color: #666;
    margin-top: 40px;
    padding: 20px;
    border-top: 1px solid #ddd;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_train_model():
    """Load dataset and train Random Forest model"""
    try:
        # Load data from Google Sheets
        csv_url = "https://docs.google.com/spreadsheets/d/1MIDhsUmyD4bwkJCWwkmccCP1gAhEUDMSJBl16qVf_vY/export?format=csv"
        
        response = requests.get(csv_url)
        if response.status_code == 200:
            df = pd.read_csv(StringIO(response.text))
        else:
            st.error("Could not load data from Google Sheets")
            return None, None, None, None
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Encode categorical features
        encoders = {}
        encoders['NPs'] = LabelEncoder()
        df['NPs_encoded'] = encoders['NPs'].fit_transform(df['NPs'])
        
        encoders['class'] = LabelEncoder()
        df['class_encoded'] = encoders['class'].fit_transform(df['class'])
        
        # Prepare features and target
        feature_cols = ['NPs_encoded', 'coresize', 'hydrosize', 'surfcharge', 'surfarea', 'Ec', 'Expotime', 'dosage', 'e', 'NOxygen']
        X = df[feature_cols]
        y = df['class_encoded']
        
        # Scale numeric features
        scaler = StandardScaler()
        numeric_cols = ['coresize', 'hydrosize', 'surfcharge', 'surfarea', 'Ec', 'Expotime', 'dosage', 'e', 'NOxygen']
        X_scaled = X.copy()
        X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        
        # Train Random Forest
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_scaled, y)
        
        return rf, encoders, scaler, df.describe()
        
    except Exception as e:
        st.error(f"Error loading data or training model: {str(e)}")
        return None, None, None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">NanoToxiScope</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">A Web Application predicting The toxicity status of nanoparticles</p>', unsafe_allow_html=True)
    
    # Load model and data
    model, encoders, scaler, data_stats = load_and_train_model()
    
    if model is None:
        st.error("Failed to load the model. Please check the data source.")
        return
    
    # Input section header
    st.markdown('<p class="input-section">Give Input Parameters</p>', unsafe_allow_html=True)
    
    # Input form in 4 rows, 3 columns layout
    # Row 1
    col1, col2, col3 = st.columns(3)
    
    with col1:
        nps_option = st.selectbox(
            "Nano Particle",
            options=['Al2O3', 'CuO', 'Fe2O3', 'TiO2', 'ZnO'],
            index=0
        )
    
    with col2:
        coresize = st.number_input(
            "Core Size",
            min_value=7.5,
            max_value=125.0,
            value=45.3,
            step=0.1,
            help="Core size of the nanoparticles (7.5 - 125.0)"
        )
    
    with col3:
        hydrosize = st.number_input(
            "Hydrodynamic Size", 
            min_value=74.0,
            max_value=1843.0,
            value=327.0,
            step=1.0,
            help="Hydrodynamic size of the nanoparticles (74.0 - 1843.0)"
        )
    
    # Row 2
    col1, col2, col3 = st.columns(3)
    
    with col1:
        surfcharge = st.number_input(
            "Surface Charge",
            min_value=-41.6,
            max_value=42.8,
            value=-9.3,
            step=0.1,
            help="Surface charge of the nanoparticles (-41.6 - 42.8)"
        )
    
    with col2:
        surfarea = st.number_input(
            "Surface Area",
            min_value=7.0,
            max_value=210.0,
            value=24.1,
            step=0.1,
            help="Surface area of the nanoparticles (7.0 - 210.0)"
        )
    
    with col3:
        ec = st.number_input(
            "Electric Charge",
            min_value=-5.17,
            max_value=-1.51,
            value=-3.89,
            step=0.01,
            help="Electric charge (-5.17 - -1.51)"
        )
    
    # Row 3
    col1, col2, col3 = st.columns(3)
    
    with col1:
        expotime = st.number_input(
            "Exposure Time",
            min_value=3,
            max_value=72,
            value=24,
            step=1,
            help="Exposure time (3 - 72)"
        )
    
    with col2:
        dosage = st.number_input(
            "Dosage",
            min_value=0.00001,
            max_value=300.0,
            value=25.0,
            step=0.1,
            help="Amount of material used (0.00001 - 300.0)"
        )
    
    with col3:
        energy_e = st.number_input(
            "Energy e",
            min_value=1.54,
            max_value=1.90,
            value=1.65,
            step=0.01,
            help="Energy-related feature (1.54 - 1.90)"
        )
    
    # Row 4 - Single input in center
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        noxygen = st.number_input(
            "Number of Oxygen Atoms",
            min_value=1,
            max_value=3,
            value=1,
            step=1,
            help="Number of oxygen atoms (1 - 3)"
        )
    
    # Submit button
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        submit_button = st.button("Submit to see the Toxicity Status", type="primary")
    
    # Prediction and results
    if submit_button:
        try:
            # Encode categorical input
            nps_encoded = encoders['NPs'].transform([nps_option])[0]
            
            # Prepare input data
            input_data = np.array([[
                nps_encoded, coresize, hydrosize, surfcharge, surfarea, 
                ec, expotime, dosage, energy_e, noxygen
            ]])
            
            # Scale numeric features
            input_scaled = input_data.copy()
            numeric_indices = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # All except NPs_encoded (index 0)
            input_scaled[:, numeric_indices] = scaler.transform(input_data[:, numeric_indices])
            
            # Make prediction
            prediction = model.predict(input_scaled)[0]
            prediction_proba = model.predict_proba(input_scaled)[0]
            
            # Decode prediction
            toxicity_status = encoders['class'].inverse_transform([prediction])[0]
            confidence = max(prediction_proba) * 100
            
            # Display results
            st.markdown("<br>", unsafe_allow_html=True)
            
            result_class = "toxic-result" if toxicity_status == "Toxic" else "non-toxic-result"
            
            st.markdown(f"""
            <div class="result-container {result_class}">
                <p class="result-text">The Toxicity Status of the nanoparticle is</p>
                <h2 style="margin: 10px 0; font-size: 2.5rem;">{toxicity_status}</h2>
                <p style="font-size: 1.1rem; margin-top: 15px;">Confidence: {confidence:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    
    else:
        # Show empty result container
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-container">
            <p class="result-text">The Toxicity Status of the nanoparticle is</p>
            <p style="font-size: 1.2rem; color: #666; margin-top: 15px;">Click Submit to see results</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>The Random Forest Based Nanoparticle Toxicity Prediction Web application is Developed By <strong>Md. Nahul Rahman</strong></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()