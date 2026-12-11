
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

#importing functions from the pulsar file
from pulsar import L, GradL

df=pd.read_csv("dataset/pulsar_detection.csv")
X=df[['Profile_mean', 'Profile_stdev', 'Profile_kurtosis']].values
y=df['class'].values

model = LogisticRegression(max_iter=10000)
model.fit(X, y)

w_skl = np.concatenate((model.intercept_, model.coef_.ravel())) 

print(" ---Sklearn weights and bias: ---")
print(w_skl)    #[-8.53695405  0.02416434  0.01803544  4.96621701]

m,n=X.shape
X_aug=np.concatenate((np.ones((m, 1)), X), axis=1)

#Calculating log-likelihood and gradient
L_skl = L(X_aug, y, w_skl) # -0.11
GradL_skl = GradL(X_aug, y, w_skl)

print("Log-likelihood:", L_skl) #96.88%
print("Gradient:", GradL_skl)
print("Gradient magnitude:", np.linalg.norm(GradL_skl))

# Training accuracy
y_pred = model.predict(X)
accuracy = np.mean(y_pred == y) * 100
print("Training accuracy:", accuracy, "%")
