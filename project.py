import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


# ===================================================
# LOAD DATASET
# ===================================================

df = pd.read_excel("/Users/divyanshurawat/Downloads/Agriculture-Analysis/rao.xlsx")

# remove blank rows
df.dropna(how='all', inplace=True)

# remove top rows
df = df.iloc[2:]

# reset index
df.reset_index(drop=True, inplace=True)

# fill missing values
df['State'] = df['State'].ffill()
df['District'] = df['District'].ffill()
df['Year'] = df['Year'].ffill()

# clean numbering
df['State'] = df['State'].astype(str).str.replace(r'^\d+\.\s*','',regex=True)
df['District'] = df['District'].astype(str).str.replace(r'^\d+\.\s*','',regex=True)


# ===================================================
# USE BANANA DATA
# ===================================================

banana = df[['State','District','Year','Banana','Unnamed: 4','Unnamed: 5']].copy()

banana.columns = [
'State','District','Year',
'Area',
'Production',
'Yield'
]

banana['Area'] = pd.to_numeric(banana['Area'], errors='coerce')
banana['Production'] = pd.to_numeric(banana['Production'], errors='coerce')
banana['Yield'] = pd.to_numeric(banana['Yield'], errors='coerce')

banana.dropna(inplace=True)

print(banana.head())


# ===================================================
# GRAPH 1 YEARLY PRODUCTION
# ===================================================

yearly = banana.groupby('Year')['Production'].sum()

plt.figure(figsize=(12,6))
yearly.plot(kind='line', marker='o')

plt.title("Yearly Banana Production Trend",
fontsize=14,fontweight='bold')

plt.xlabel("Year")
plt.ylabel("Production")
plt.grid(True)
plt.show()


# ===================================================
# GRAPH 2 TOP STATES
# ===================================================

state = banana.groupby('State')['Production'].sum().nlargest(10)

plt.figure(figsize=(12,6))
state.plot(kind='bar')

plt.title("Top States by Banana Production",
fontsize=14,fontweight='bold')

plt.xlabel("State")
plt.ylabel("Production")
plt.xticks(rotation=45)
plt.show()


# ===================================================
# GRAPH 3 AREA VS PRODUCTION
# ===================================================

plt.figure(figsize=(8,6))

sns.scatterplot(x='Area', y='Production', data=banana)

plt.title("Area vs Production",
fontsize=14,fontweight='bold')

plt.show()


# ===================================================
# GRAPH 4 YIELD DISTRIBUTION
# ===================================================

plt.figure(figsize=(10,5))

plt.hist(banana['Yield'], bins=25)

plt.title("Yield Distribution",
fontsize=14,fontweight='bold')

plt.show()


# ===================================================
# GRAPH 5 BOXPLOT
# ===================================================

plt.figure(figsize=(10,5))

sns.boxplot(x=banana['Production'])

plt.title("Production Outliers")

plt.show()


# ===================================================
# GRAPH 6 HEATMAP
# ===================================================

corr = banana[['Area','Production','Yield']].corr()

plt.figure(figsize=(8,6))

sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()


# ===================================================
# MACHINE LEARNING
# ===================================================

X = banana[['Area','Yield']]
y = banana['Production']

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("R2 Score :", r2_score(y_test,y_pred))
print("RMSE :", rmse)


# ===================================================
# REGRESSION
# ===================================================

plt.figure(figsize=(8,6))

plt.scatter(y_test[:300], y_pred[:300])

plt.title("Actual vs Predicted Production")

plt.xlabel("Actual")
plt.ylabel("Predicted")

plt.show()


# ===================================================
# FINAL CONCLUSION
# ===================================================

print("""
1. Banana production changes yearly.

2. Some states dominate banana production.

3. Larger area generally gives higher production.

4. Yield efficiency varies.

5. Machine learning predicts production well.
""")