# 🏙️ Mumbai PropRadar (v1.0 - MVP)

An end-to-end data engineering and predictive machine learning pipeline that indexes residential property listings across Mumbai, engineers geographic transit-proximity matrices, and deploys a Random Forest regression engine to compute fair-market asset valuations.

---

## 🏗️ System Architecture

1. **Ingestion Layer:** Engineered a robust, automated scraping pipeline using Python to extract raw unstructured property data directly via network API layers.
2. **Database & Spatial Engine:** Automated relational schema ingestion inside a local PostgreSQL database. Calculated hyper-local spatial metrics (distance to the nearest railway station and highway entry node) utilizing the Spherical Law of Cosines via highly optimized database queries.
3. **Machine Learning Pipeline:** Sanitized a training pool of 727 high-integrity residential rows. Mitigated target leakage by dropping derived pricing features, and eliminated high-cardinality categorical overfitting inside the `locality` feature array using Target Encoding.
4. **Presentation UI:** Built and served an interactive local dashboard using Streamlit, allowing users to dynamically modify property dimensions and instantly run model inference.

---

## 📊 Model Performance Matrix

* **Algorithm:** Random Forest Regressor
* **Model Accuracy ($R^2$ Score):** **83.11%** (Explains 83.11% of pricing variance across the Mumbai real estate market)
* **Feature Importances:**
  * `area_sqft` : 72.94% (Primary Driver)
  * `locality_encoded` : 21.12% (Micro-market Premium Factor)
  * `bhk`, `dist_to_rail_km`, `dist_to_highway_km` : ~6.0% (Structural Fine-tuners)

---

## 🛠️ Local Installation & Execution

### 1. System Requirements
* Ubuntu Linux Environment
* Python 3.10+
* PostgreSQL Database Server

### 2. Dependency Setup
```bash
# Clone the repository
git clone git@github.com:YOUR_USERNAME/mumbai-propradar.git
cd mumbai-propradar

# Install production libraries
pip install streamlit pandas numpy scikit-learn psycopg2-binary sqlalchemy joblib
