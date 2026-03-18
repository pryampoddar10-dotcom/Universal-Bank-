
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("Universal Bank Personal Loan Marketing Intelligence Dashboard")

data = pd.read_csv("UniversalBank.csv")

st.header("Descriptive Analytics")
col1,col2 = st.columns(2)

with col1:
    st.subheader("Age Distribution")
    fig, ax = plt.subplots()
    ax.hist(data["Age"], bins=20)
    st.pyplot(fig)
    st.write("Shows distribution of customer ages to understand life stage targeting.")

with col2:
    st.subheader("Income Distribution")
    fig, ax = plt.subplots()
    ax.hist(data["Income"], bins=20)
    st.pyplot(fig)
    st.write("Income helps determine repayment capacity and loan eligibility.")

st.subheader("Loan Acceptance Rate")
st.write(data["Personal Loan"].value_counts(normalize=True))

X = data.drop(columns=["Personal Loan","ID","ZIPCode"])
y = data["Personal Loan"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

models = {
"Decision Tree":DecisionTreeClassifier(),
"Random Forest":RandomForestClassifier(),
"Gradient Boosting":GradientBoostingClassifier()
}

results=[]
roc_data={}

for name,model in models.items():
    model.fit(X_train,y_train)
    preds=model.predict(X_test)
    probs=model.predict_proba(X_test)[:,1]

    results.append({
        "Model":name,
        "Train Accuracy":model.score(X_train,y_train),
        "Test Accuracy":accuracy_score(y_test,preds),
        "Precision":precision_score(y_test,preds),
        "Recall":recall_score(y_test,preds),
        "F1 Score":f1_score(y_test,preds)
    })

    fpr,tpr,_=roc_curve(y_test,probs)
    roc_data[name]=(fpr,tpr,auc(fpr,tpr))

    cm=confusion_matrix(y_test,preds)
    st.subheader(f"Confusion Matrix - {name}")
    st.write(cm)

st.header("Model Performance Comparison")
st.dataframe(pd.DataFrame(results))

st.header("ROC Curve Comparison")
fig,ax=plt.subplots()
for name,(fpr,tpr,roc_auc) in roc_data.items():
    ax.plot(fpr,tpr,label=f"{name} AUC={roc_auc:.2f}")
ax.plot([0,1],[0,1],'--')
ax.legend()
st.pyplot(fig)

st.header("Upload Customer Data for Prediction")

uploaded=st.file_uploader("Upload CSV")

if uploaded:
    new_data=pd.read_csv(uploaded)
    model=RandomForestClassifier()
    model.fit(X,y)
    preds=model.predict(new_data)
    probs=model.predict_proba(new_data)[:,1]
    new_data["Predicted Personal Loan"]=preds
    new_data["Acceptance Probability"]=probs
    st.dataframe(new_data)
    csv=new_data.to_csv(index=False).encode()
    st.download_button("Download Predictions",csv,"predictions.csv","text/csv")
