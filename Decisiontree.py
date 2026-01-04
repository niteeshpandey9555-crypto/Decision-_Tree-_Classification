
from google.colab import files
uploaded = files.upload()
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn import tree

# 1. Data Load 
df = pd.read_csv('salaries.csv')

# 2. Data PreproceLabelEncoder (text to numbers convert)
le_company = LabelEncoder()
le_job = LabelEncoder()
le_degree = LabelEncoder()

df['company_n'] = le_company.fit_transform(df['company'])
df['job_n'] = le_job.fit_transform(df['job'])
df['degree_n'] = le_degree.fit_transform(df['degree'])

# old columns drop and target variable alag karege
inputs = df.drop(['company', 'job', 'degree', 'salary_more_then_100k'], axis='columns')
target = df['salary_more_then_100k']

# 3. Model Create aur Train 
model = tree.DecisionTreeClassifier()
model.fit(inputs, target)

# 4. Accuracy Check by niteesh k pdy
score = model.score(inputs, target)
print(f"Model Accuracy: {score * 100}%")

# 5. Prediction (Example: Google, Computer Programmer, Masters)
# Note: Aapko encoded numbers pass karne honge
prediction = model.predict([[2, 1, 1]]) # 2=google, 1=computer programmer, 1=masters
print(f"Prediction (1 means >100k): {prediction[0]}")
