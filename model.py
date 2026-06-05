import pandas as pd
import joblib as jb
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# from sklearn.model_selection import cross_val_score


heart = pd.read_csv('heart_disease_clean.csv')

x = heart.drop(['heart_disease'], axis=1)
y = heart['heart_disease']

num_cols = ['age', 'bp', 'cholesterol', 'max_hr', 'st_depression']

cat_cols = [
    'sex', 'chest_pain_type', 'fbs_over_120', 'ekg_results',
    'exercise_angina', 'slope_of_st', 
    'number_of_vessels_fluro', 'thallium'
]

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
])

pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(class_weight='balanced', random_state=42))
])

pipe.fit(x,y)


# scores = cross_val_score(pipe, x, y, cv=5 , scoring='f1')
# print(scores.mean())

jb.dump(pipe, 'model.joblib')
