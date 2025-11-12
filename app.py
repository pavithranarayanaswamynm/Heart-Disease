# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 17:15:58 2025

@author: Admin
"""

from flask import Flask, render_template, request 
import pandas as pd 
from sklearn.ensemble import RandomForestClassifier 
app = Flask(__name__) 
# Input field configuration 
form_fields = [ 
{"label": "Age", "name": "age"}, 
{"label": "Gender (1=Male, 0=Female)", "name": "sex"}, 
{"label": "CP", "name": "cp"}, 
{"label": "Trestbps", "name": "trestbps"}, 
{"label": "Chol", "name": "chol"}, 
{"label": "FBS", "name": "fbs"}, 
{"label": "Restecg", "name": "restecg"}, 
{"label": "Thalach", "name": "thalach"}, 
{"label": "Exang", "name": "exang"}, 
{"label": "Oldpeak", "name": "oldpeak"}, 
{"label": "Slope", "name": "slope"}, 
{"label": "CA", "name": "ca"}, 
{"label": "Thal", "name": "thal"} 
] 
@app.route('/') 
def index(): 
    return render_template("form.html", fields=form_fields) 
@app.route('/predict', methods=['POST']) 
def predict(): 
# Get form data 
    input_data = [request.form[field['name']] for field in form_fields] 
# Preprocess and load model 
    df = pd.read_csv('pc.csv') 
    df.loc[df['heartpred'].isin([2, 3, 4]), 'heartpred'] = 1 
    df['slope'].fillna(df['slope'].median(), inplace=True) 
    df['ca'].fillna(df['ca'].median(), inplace=True) 
    df['thal'].fillna(df['thal'].median(), inplace=True) 
    predictors = [field['name'] for field in form_fields] 
    X = df[predictors] 
    y = df['heartpred'] 
    model = RandomForestClassifier() 
    model.fit(X, y) 
    # Predict 
    input_data = [float(i) for i in input_data] 
    prediction = model.predict([input_data])[0] 
    result = "No Heart Disease" if prediction == 0 else "Heart Disease" 
    return render_template("result.html", result=result) 
if __name__ == '__main__': 
     app.run(debug=False) 