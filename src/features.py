import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# We define the columns based on the PDF description
# Clock 0: Demographics, Application, Financial, Economy
CLOCK_0_COLS = [
    'marital_status', 'nationality', 'gender', 'age_at_enrollment', 'displaced', 
    'special_needs', 'international', 'mother_qualification', 'father_qualification', 
    'mother_occupation', 'father_occupation', 'application_mode', 'application_order', 
    'course', 'daytime_attendance', 'previous_qualification', 'previous_qualification_grade', 
    'admission_grade', 'debtor', 'tuition_up_to_date', 'scholarship_holder', 
    'unemployment_rate', 'inflation_rate', 'gdp'
]

# Clock 1: Clock 0 + Semester 1
CLOCK_1_COLS = CLOCK_0_COLS + [
    'sem1_credited', 'sem1_enrolled', 'sem1_evaluations', 'sem1_approved', 
    'sem1_without_evaluations', 'sem1_grade'
]

# Clock 2: Clock 1 + Semester 2
CLOCK_2_COLS = CLOCK_1_COLS + [
    'sem2_credited', 'sem2_enrolled', 'sem2_evaluations', 'sem2_approved', 
    'sem2_without_evaluations', 'sem2_grade'
]

# These are the ones that are actually categorical despite being numbers
CATEGORICAL_COLS = [
    'marital_status', 'nationality', 'mother_qualification', 'father_qualification', 
    'mother_occupation', 'father_occupation', 'application_mode', 'course', 'previous_qualification'
]

def prepare_features(train_df, val_df, test_df, clock_cols):
    """
    Prepares features for a specific clock.
    - Drops target and student_id
    - One-hot encodes categorical columns
    - Returns X_train, y_train, X_val, y_val, X_test
    """
    
    # 1. Separate target (Dropout = 1, others = 0)
    y_train = (train_df['target'] == 'Dropout').astype(int)
    y_val = (val_df['target'] == 'Dropout').astype(int)
    
    # 2. Drop non-feature columns
    drop_cols = ['student_id', 'target']
    
    # Keep only the clock columns
    X_train = train_df[clock_cols].copy()
    X_val = val_df[clock_cols].copy()
    X_test = test_df[clock_cols].copy()
    
    # 3. Identify categorical columns present in this clock
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in clock_cols]
    num_cols_present = [c for c in clock_cols if c not in cat_cols_present]
    
    # 4. One-Hot Encode (fit on train ONLY)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_train_encoded = encoder.fit_transform(X_train[cat_cols_present])
    X_val_encoded = encoder.transform(X_val[cat_cols_present])
    X_test_encoded = encoder.transform(X_test[cat_cols_present])
    
    # 5. Recombine with numerical columns
    X_train_final = np.hstack((X_train[num_cols_present].values, X_train_encoded))
    X_val_final = np.hstack((X_val[num_cols_present].values, X_val_encoded))
    X_test_final = np.hstack((X_test[num_cols_present].values, X_test_encoded))
    
    # Get feature names for later (Phase 3 needs this for rules/importances)
    feature_names = num_cols_present + list(encoder.get_feature_names_out(cat_cols_present))
    
    return X_train_final, y_train, X_val_final, y_val, X_test_final, feature_names