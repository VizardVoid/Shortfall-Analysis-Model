import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load data
file_path = r"C:\Users\krish\OneDrive\Desktop\ECHS Patient Case (IPD).xlsx"
df = pd.read_excel(file_path)

# Drop missing values
df = df.dropna(subset=[
    'ShortSettlement', 'Settlement Amount', 'Claim_Amount',
    'Parent_Hospital_Name', 'city', 'state'
])

# Derived fields
df['Realisation'] = df['Settlement Amount'] / df['Claim_Amount']
df['Significant_Shortfall'] = df['Settlement Amount'] < (0.7 * df['Claim_Amount'])

# Grouping
state_wise = df.groupby('state')['ShortSettlement'].sum().sort_values(ascending=False)
city_wise = df.groupby('city')['ShortSettlement'].sum().sort_values(ascending=False)
hospital_wise = df.groupby('Parent_Hospital_Name')['ShortSettlement'].sum().sort_values(ascending=False)

# Department handling
if 'Department' not in df.columns:
    df['Department'] = 'Unknown'
dept_wise = df.groupby('Department')['ShortSettlement'].sum().sort_values(ascending=False)

# Print outputs
print("\n📍 Top 10 States:\n", state_wise.head(10))
print("\n📍 Top 10 Cities:\n", city_wise.head(10))
print("\n📍 Top 10 Hospitals:\n", hospital_wise.head(10))
print("\n📍 Top 10 Departments:\n", dept_wise.head(10))

# MODEL
features = ['Claim_Amount', 'Approved Amount', 'Settlement Amount']
categorical = ['Parent_Hospital_Name', 'city', 'Department']

df_encoded = pd.get_dummies(df[features + categorical], drop_first=True)
target = df['ShortSettlement']

X_train, X_test, y_train, y_test = train_test_split(df_encoded, target, test_size=0.2, random_state=42)

# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
print("\n📊 Linear Regression R²:", r2_score(y_test, lr_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))

# XGBoost
xgb_model = XGBRegressor(objective='reg:squarederror', random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
print("\n📈 XGBoost Regression R²:", r2_score(y_test, xgb_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, xgb_pred)))

# Export summary EXCEL
with pd.ExcelWriter('shortfall_summary.xlsx') as writer:
    state_wise.to_frame('Shortfall').to_excel(writer, sheet_name='State Wise')
    city_wise.to_frame('Shortfall').to_excel(writer, sheet_name='City Wise')
    hospital_wise.to_frame('Shortfall').to_excel(writer, sheet_name='Hospital Wise')
    dept_wise.to_frame('Shortfall').to_excel(writer, sheet_name='Department Wise')

# -----------------------------
# 📊 SHOW ALL GRAPHS TOGETHER
# -----------------------------
fig, axs = plt.subplots(2, 2, figsize=(16, 12))

# Hospitals
axs[0, 0].barh(hospital_wise.head(10).index, hospital_wise.head(10), color='skyblue')
axs[0, 0].set_title('Top 10 Hospitals by Shortfall')
axs[0, 0].invert_yaxis()

# Cities
axs[0, 1].barh(city_wise.head(10).index, city_wise.head(10), color='salmon')
axs[0, 1].set_title('Top 10 Cities by Shortfall')
axs[0, 1].invert_yaxis()

# Departments
axs[1, 0].barh(dept_wise.head(10).index, dept_wise.head(10), color='green')
axs[1, 0].set_title('Top 10 Departments by Shortfall')
axs[1, 0].invert_yaxis()

# States
axs[1, 1].barh(state_wise.head(10).index, state_wise.head(10), color='orange')
axs[1, 1].set_title('Top 10 States by Shortfall')
axs[1, 1].invert_yaxis()

plt.tight_layout()
plt.show()
