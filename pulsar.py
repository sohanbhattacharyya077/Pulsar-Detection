import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df=pd.read_csv("dataset/pulsar_detection.csv")

y=df["class"].values
X=df[['Profile_mean', 'Profile_stdev', 'Profile_kurtosis']].values

#   Scatter plot

X0, X1=[], []
for i in range(len(X)):
    if y[i]==0:          #differentiating between classes
        X0.append(X[i])
    else:
        X1.append(X[i])
X0 = np.array(X0)
X1 = np.array(X1)   

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')
# plotting separately X1 and X0
ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], color="blue", label='Pulsar')
ax.scatter(X0[:, 0], X0[:, 1], X0[:, 2], color="green", label='Non-pulsar')


# Training model

m,n=X.shape  # m=no of trainig data, n= no of features
w=np.zeros(n+1)  # weights, taking bias in w[0]
X=np.concatenate((np.ones((m,1)), X), axis=1)  # taking x0=1 for the bias term
eta=X@w    # natural parameter

def sig(x):    # defining sigmoid func
    return 1/(1+np.exp(-x))
hw=sig(eta)    # hypothesis function for P(Y=1|X=x;w)

#defining log likelihood (/ m)
def L(X_data, y_data, w):   
    h=sig(X_data@w)
    l=np.dot(y_data, np.log(h)) + np.dot((1-y_data), np.log(1-h))
    return l/len(y_data)

def GradL(X_data, y_data, w): # finding gradient
    return X_data.T @ (y_data-sig(X_data@w))/len(y_data)

print("Initial L and gradL: ", L(X,y,w), GradL(X,y,w))

alpha=0.000001
itn=100000
L_tracker=[]
def grad_asc(alpha, iterations, X_data, y_data, w):
    for i in range(iterations):
        w+=alpha * GradL(X_data, y_data, w)
        L_tracker.append(L(X_data, y_data, w))
    return w

w=grad_asc(alpha, itn, X,y,w)
print("Parameter list after grad_ascent: ", w)
print("Final cost: ", L(X,y,w))
print("Final grad: ", GradL(X,y,w))


y_prob = sig(X @ w)
y_pred = (y_prob >= 0.5).astype(int)
accuracy = np.mean(y_pred == y)
print("Accuracy:", accuracy * 100, "%")


ax.set_xlabel('Profile mean')
ax.set_ylabel('Profile standard deviation')
ax.set_zlabel('Profile kurtosis')

ax.set_title('Pulsar Classification')
ax.legend()


fig2=plt.figure()
plt.plot(np.array(L_tracker))
plt.xlabel("Iterations")
plt.ylabel("Log-likelihood")
plt.title("Log-Likelihood vs #iterations")
plt.grid()

plt.show()
