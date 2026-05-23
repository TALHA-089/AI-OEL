import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess():
    """Loads CSVs, performs train/test splits, scales features, and encodes targets."""
    print("Loading datasets...")
    
    # 1. Classification
    df_class = pd.read_csv('data/Crop_recommendation.csv')
    X_class = df_class.drop(columns=['label'])
    y_class = df_class['label']
    
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)
    
    scaler_class = StandardScaler()
    Xc_train_scaled = scaler_class.fit_transform(Xc_train)
    Xc_test_scaled = scaler_class.transform(Xc_test)
    
    le = LabelEncoder()
    yc_train_encoded = le.fit_transform(yc_train)
    yc_test_encoded = le.transform(yc_test)
    
    # 2. Regression
    df_reg = pd.read_csv('data/yield_df.csv')
    target_col = 'hg/ha_yield'
    numeric_cols = df_reg.select_dtypes(include=['float64', 'int64']).columns
    features_reg = [c for c in numeric_cols if c not in [target_col, 'Unnamed: 0', 'Year']]
    
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(df_reg[features_reg], df_reg[target_col], test_size=0.2, random_state=42)
    
    scaler_reg = StandardScaler()
    Xr_train_scaled = scaler_reg.fit_transform(Xr_train)
    Xr_test_scaled = scaler_reg.transform(Xr_test)
    
    return (Xc_train_scaled, Xc_test_scaled, yc_train_encoded, yc_test_encoded, 
            Xr_train_scaled, Xr_test_scaled, yr_train, yr_test, 
            scaler_class, scaler_reg, le, X_class.columns, features_reg)