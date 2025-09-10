
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import PolynomialFeatures

# Loading
try:
    feature = pd.read_csv("Loan_default.csv")
    print("Data loaded successfully!")
    print(f"Dataset shape: {feature.shape}")
    print("\nFirst few rows:")
    print(feature.head())
except FileNotFoundError:
    print("Error: Loan_default.csv file not found!")
    print("Please make sure the CSV file is in the same directory as this script.")
    exit()

# Check for string columns that need encoding
print("\nData types:")
print(feature.dtypes)

print("\nUnique values in categorical columns:")
categorical_cols = feature.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"{col}: {feature[col].unique()}")

"""Feature Engineering"""

# Handle binary Yes/No columns first
binary_cols = []
for col in feature.columns:
    if feature[col].dtype == 'object':
        unique_vals = feature[col].unique()
        if len(unique_vals) == 2 and set(unique_vals) == {'Yes', 'No'}:
            binary_cols.append(col)
            feature[col] = feature[col].map({'Yes': 1, 'No': 0})

print(f"\nBinary columns converted: {binary_cols}")

# Initialized a variable representing those columns which has numerical data
numeric_cols = ['Age', 'Income', 'CreditScore', 'MonthsEmployed', 'NumCreditLines', 
                'InterestRate', 'LoanTerm', 'DTIRatio', 'LoanAmount']

# Filter numeric_cols to only include columns that actually exist in the dataframe
numeric_cols = [col for col in numeric_cols if col in feature.columns]
print(f"\nNumeric columns for scaling: {numeric_cols}")

# Standardization
if numeric_cols:
    scaler = StandardScaler()
    stan_cols = scaler.fit_transform(feature[numeric_cols])
    feature[numeric_cols] = pd.DataFrame(stan_cols, columns=numeric_cols, index=feature.index)
    print("Standardization completed!")

# Initialized variables for categorical encoding
ordinal_cols = ['Education', 'EmploymentType']
nominal_cols = ['MaritalStatus', 'LoanPurpose']

ordinal_cols = [col for col in ordinal_cols if col in feature.columns]
nominal_cols = [col for col in nominal_cols if col in feature.columns]

print(f"\nOrdinal columns: {ordinal_cols}")
print(f"Nominal columns: {nominal_cols}")

# Applying encoding using column transformer
if ordinal_cols or nominal_cols:
    transformers = []
    if ordinal_cols:
        transformers.append(('ord', OrdinalEncoder(), ordinal_cols))
    if nominal_cols:
        transformers.append(('nom', OneHotEncoder(sparse_output=False, drop='first'), nominal_cols))
    
    transform = ColumnTransformer(transformers=transformers, remainder='passthrough')
    X_transformed = transform.fit_transform(feature)
    
    # Get feature names
    final_cols = []
    if ordinal_cols:
        final_cols.extend(ordinal_cols)
    if nominal_cols:
        ohe_features = transform.named_transformers_['nom'].get_feature_names_out(nominal_cols)
        final_cols.extend(list(ohe_features))
    
    # Add passthrough columns
    passthrough_cols = feature.drop(columns=ordinal_cols + nominal_cols).columns.to_list()
    final_cols.extend(passthrough_cols)
    
    df_transformed = pd.DataFrame(X_transformed, columns=final_cols)
else:
    df_transformed = feature.copy()

# Convert to numeric
print("\nConverting all columns to numeric...")
for col in df_transformed.columns:
    df_transformed[col] = pd.to_numeric(df_transformed[col], errors='coerce')

# Drop LoanID if it exists
if 'LoanID' in df_transformed.columns:
    df_transformed = df_transformed.drop(columns=['LoanID'])

print("\nChecking for non-numeric data:")
print(df_transformed.dtypes)

# handling nulls
print("\nNull values check:")
null_counts = df_transformed.isnull().sum()
print(null_counts[null_counts > 0])

df_transformed = df_transformed.fillna(0)

print(f"\nFinal transformed dataset shape: {df_transformed.shape}")
print("\nFirst few rows of transformed data:")
print(df_transformed.head())

try:
    cov_matrix = df_transformed.cov()
    print("\nCovariance matrix calculated successfully!")
    
    # covariance matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cov_matrix, cmap='coolwarm', annot=False, fmt='.2f')
    plt.title("Covariance Matrix")
    plt.tight_layout()
    plt.show()
    
except Exception as e:
    print(f"Error calculating covariance matrix: {e}")
    print("Data types in df_transformed:")
    print(df_transformed.dtypes)


if 'Default' in df_transformed.columns:
    print("\n" + "="*50)
    print("MACHINE LEARNING MODELS")
    print("="*50)
    
    # Prepare data for machine learning
    data = df_transformed.to_numpy()
    target_var = df_transformed.columns.get_loc('Default')
    X_var = np.delete(data, target_var, axis=1)
    y_target = data[:, target_var]
    
    print(f"Features shape: {X_var.shape}")
    print(f"Target shape: {y_target.shape}")
    print(f"Target distribution: {dict(zip(*np.unique(y_target, return_counts=True)))}")
    
    # Logistic Regression
    print("\n1. Basic Logistic Regression:")
    X_train, X_test, y_train, y_test = train_test_split(X_var, y_target, test_size=0.2, random_state=42)
    logReg = LogisticRegression(class_weight='balanced', penalty=None, solver='sag', max_iter=1000)
    logReg.fit(X_train, y_train)
    y_pred = logReg.predict(X_test)
    
    # Feature importance
    feature_names = df_transformed.drop(columns=['Default']).columns.tolist()
    coefficients = pd.DataFrame(logReg.coef_.flatten(), index=feature_names, columns=['Coefficient'])
    print("\nTop 10 Most Important Features:")
    print(coefficients.abs().sort_values(by='Coefficient', ascending=False).head(10))
    
    print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)
    
    # SMOTE + Logistic Regression
    print("\n2. SMOTE + Logistic Regression:")
    smote = SMOTE()
    X_resampled, y_resampled = smote.fit_resample(X_var, y_target)
    print(f"After SMOTE - Target distribution: {dict(zip(*np.unique(y_resampled, return_counts=True)))}")
    
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)
    lor1 = LogisticRegression(penalty=None, solver='sag', max_iter=1000)
    lor1.fit(X_train1, y_train1)
    y_pred1 = lor1.predict(X_test1)
    print(f'Accuracy: {accuracy_score(y_test1, y_pred1):.4f}')
    print("\nClassification Report:")
    print(classification_report(y_test1, y_pred1))
    
    # Polynomial Features + Logistic Regression
    print("\n3. Polynomial Features + Logistic Regression:")
    poly = PolynomialFeatures(degree=2, include_bias=False) 
    X_feature = poly.fit_transform(X_var)
    print(f"After polynomial transformation: {X_feature.shape}")
    
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X_feature, y_target, test_size=0.2, random_state=42)
    logReg2 = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced', solver='sag', max_iter=1000)
    logReg2.fit(X_train2, y_train2)
    y_pred2 = logReg2.predict(X_test2)
    
    print(f"Accuracy with Polynomial Features: {accuracy_score(y_test2, y_pred2):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test2, y_pred2))
    
else:
    print("\nWarning: 'Default' column not found. Cannot proceed with machine learning models.")
    print("Available columns:", df_transformed.columns.tolist())

print("\n" + "="*50)
print("="*50)