import pandas as pd
import numpy as np
import json
import os
import base64
import zlib

# Selected features used by the model (from training)
SELECTED_FEATURES = [
    "Policy_Cancelled_Post_Purchase", "Policy_Start_Year", "Policy_Start_Week",
    "Policy_Start_Day", "Grace_Period_Extensions", "Previous_Policy_Duration_Months",
    "Adult_Dependents", "Child_Dependents", "Infant_Dependents", "Region_Code",
    "Existing_Policyholder", "Previous_Claims_Filed", "Years_Without_Claims",
    "Policy_Amendments_Count", "Broker_ID", "Employer_ID",
    "Underwriting_Processing_Days", "Vehicles_on_Policy", "Custom_Riders_Requested",
    "Broker_Agency_Type", "Deductible_Tier", "Acquisition_Channel",
    "Payment_Schedule", "Employment_Status", "Estimated_Annual_Income",
    "Days_Since_Quote", "Policy_Start_Month", "Has_Employer", "Has_Broker",
    "Total_Dependents", "Has_Family", "Has_Young_Children", "Income_Per_Capita",
    "Dependency_Burden", "Sole_Breadwinner", "Income_Tier",
    "Financial_Stress_Score", "Customization_Score", "Rider_Per_Income",
    "Log_Income", "Loyalty_Score", "Claims_Rate", "Safety_Score",
    "Family_Auto_Score", "Processing_Complexity", "Deductible_Rank",
    "Employer_Frequency", "Broker_Frequency", "Has_Vehicle", "Is_Multi_Vehicle",
    "Income_Per_Vehicle", "Claims_Free_Driving", "Vehicles_Per_Dependent",
]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Embedded preprocessing config (compressed)
_CONFIG_BLOB = (
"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"
"6d+ml/9253BBeHfr7fnz+wP//8839hykWZ"
)

def _load_config():
    return json.loads(zlib.decompress(base64.b64decode(_CONFIG_BLOB)))

_CONFIG = _load_config()


def preprocess(df):
    """
    Preprocess raw test DataFrame.
    Returns a pandas DataFrame (User_ID kept).
    """
    df = df.copy()

    config = _CONFIG

    # ---- 1. Handle Missing Values ----
    df['Has_Employer'] = df['Employer_ID'].notna().astype(int)
    df['Employer_ID'] = df['Employer_ID'].fillna(-1)

    df['Has_Broker'] = df['Broker_ID'].notna().astype(int)
    df['Broker_ID'] = df['Broker_ID'].fillna(-1)

    df['Region_Code'] = df['Region_Code'].fillna('PRT')
    df['Deductible_Tier'] = df['Deductible_Tier'].fillna('Tier_1_High_Ded')
    df['Acquisition_Channel'] = df['Acquisition_Channel'].fillna('Aggregator_Site')
    df['Child_Dependents'] = df['Child_Dependents'].fillna(0)

    # ---- 2. Feature Engineering ----

    # 2.1 Household & Family
    df['Total_Dependents'] = df['Child_Dependents'] + df['Adult_Dependents'] + df['Infant_Dependents']
    df['Has_Family'] = (df['Total_Dependents'] > 0).astype(int)
    df['Has_Young_Children'] = ((df['Child_Dependents'] > 0) | (df['Infant_Dependents'] > 0)).astype(int)
    df['Income_Per_Capita'] = df['Estimated_Annual_Income'] / (1 + df['Total_Dependents'])
    df['Dependency_Burden'] = df['Total_Dependents'] / (df['Estimated_Annual_Income'] + 1)
    df['Sole_Breadwinner'] = ((df['Adult_Dependents'] == 0) & (df['Total_Dependents'] > 0)).astype(int)

    # 2.2 Financial Profile
    income_bins = [0, 20000, 35000, 50000, 75000, float('inf')]
    income_labels = [1, 2, 3, 4, 5]
    df['Income_Tier'] = pd.cut(
        df['Estimated_Annual_Income'], bins=income_bins,
        labels=income_labels, include_lowest=True
    ).astype(float)
    df['Financial_Stress_Score'] = df['Grace_Period_Extensions'] + df['Policy_Cancelled_Post_Purchase']
    df['Customization_Score'] = df['Custom_Riders_Requested'] * df['Income_Tier']
    df['Rider_Per_Income'] = df['Custom_Riders_Requested'] / (df['Estimated_Annual_Income'] + 1)
    df['Log_Income'] = np.log1p(df['Estimated_Annual_Income'])

    # 2.3 Vehicle & Auto
    df['Has_Vehicle'] = (df['Vehicles_on_Policy'] > 0).astype(int)
    df['Is_Multi_Vehicle'] = (df['Vehicles_on_Policy'] > 1).astype(int)
    df['Income_Per_Vehicle'] = df['Estimated_Annual_Income'] / (df['Vehicles_on_Policy'] + 1)
    df['Claims_Free_Driving'] = df['Years_Without_Claims'] * df['Has_Vehicle']
    df['Vehicles_Per_Dependent'] = df['Vehicles_on_Policy'] / (1 + df['Total_Dependents'])

    # 2.4 Policy History & Loyalty
    df['Loyalty_Score'] = df['Previous_Policy_Duration_Months'] / (1 + df['Grace_Period_Extensions'])
    df['Claims_Rate'] = df['Previous_Claims_Filed'] / (df['Previous_Policy_Duration_Months'] / 12 + 1)
    df['Safety_Score'] = df['Years_Without_Claims'] / (df['Previous_Claims_Filed'] + 1)

    # 2.5 Employer & Broker frequency encoding (from training data)
    employer_freq = config['employer_freq']
    broker_freq = config['broker_freq']
    df['Employer_Frequency'] = df['Employer_ID'].apply(
        lambda x: employer_freq.get(str(float(x)), 0)
    )
    df['Broker_Frequency'] = df['Broker_ID'].apply(
        lambda x: broker_freq.get(str(float(x)), 0)
    )

    # 2.6 Cross-category interactions
    df['Family_Auto_Score'] = df['Total_Dependents'] * df['Vehicles_on_Policy']
    df['Processing_Complexity'] = df['Underwriting_Processing_Days'] * df['Policy_Amendments_Count']
    deductible_rank = config['deductible_rank']
    df['Deductible_Rank'] = df['Deductible_Tier'].map(deductible_rank).fillna(2.5)

    # ---- 3. Label Encode Categorical Columns ----
    cat_encodings = config['cat_encodings']
    for col, mapping in cat_encodings.items():
        df[col] = df[col].astype(str).map(mapping).fillna(0).astype(int)

    return df


def load_model():
    """Load the tuned LightGBM model. Returns a dict."""
    import joblib

    for base in [SCRIPT_DIR, '.', os.getcwd()]:
        path = os.path.join(base, 'model.pkl')
        if os.path.exists(path):
            lgb_model = joblib.load(path)
            return {
                'lgb': lgb_model,
                'features': SELECTED_FEATURES,
            }
    raise FileNotFoundError('model.pkl not found')


def predict(df, model):
    """
    Generate predictions.
    Returns a DataFrame with User_ID and Purchased_Coverage_Bundle (int 0-9).
    """
    user_ids = df['User_ID'].values
    features = model['features']
    X = df[features]

    lgb_prob = model['lgb'].predict(X)
    preds = np.argmax(lgb_prob, axis=1).astype(int)

    return pd.DataFrame({
        'User_ID': user_ids,
        'Purchased_Coverage_Bundle': preds,
    })
