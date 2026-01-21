from flask import Flask,render_template,request,jsonify
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

application=Flask(__name__)
app=application

# load the model and scalar
with open('./models/scalar.pkl','rb') as f:
    scalar_model=pickle.load(f)

with open('./models/elastic_model.pkl','rb') as f:
    model=pickle.load(f)
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict',methods=['GET','POST'])
def predict_datapoint():
    if(request.method=="POST"):
        Temperature=float(request.form.get('Temperature'))
        RH=float(request.form.get('RH'))
        Ws=float(request.form.get('Ws'))
        Rain=float(request.form.get('Rain'))
        FFMC=float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        ISI=float(request.form.get('ISI'))
        Classes=float(request.form.get('Classes'))
        Region=float(request.form.get('Region'))
        new_scaled_data=scalar_model.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
        result=model.predict(new_scaled_data)
        return render_template('home.html',result=result)
    else:
        return render_template('home.html')




if __name__=="__main__":
    app.run(debug=True)