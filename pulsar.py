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
ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], color="red", label='Pulsar')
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

alpha=0.004
itn=100000
L_tracker=[]
def grad_asc(alpha, iterations, X_data, y_data, w):
    for i in range(iterations):
        w+=alpha * GradL(X_data, y_data, w)
        L_tracker.append(L(X_data, y_data, w))
        if np.linalg.norm(GradL(X_data, y_data, w)) < 0.01:
            print("Converged at iteration:", i+1)
            break
    return w

w=grad_asc(alpha, itn, X,y,w)   #Final list of parameters
print("Parameter list after grad_ascent: ", w)
print("Final cost: ", L(X,y,w))
print("Final grad: ", GradL(X,y,w))


#Checking accuracy
y_prob=sig(X @ w)
y_pred=np.zeros(m)
accu=np.zeros(m)
for i in range(len(y_pred)):
    if y_prob[i]>=0.5:      # taking 1 for probability >=0.5
        y_pred[i]=1
    if y_pred[i]==y[i]:
        accu[i]=1
acc=np.mean(accu)
print("Accuracy:", acc*100, "%")  # 96.16%


# Plotting decision boundary as P(Y=1|X=x;w)=0.5 => sum(wjxj)=0
# w0 + w1x1 + w2x2 + w3x3=0 so taking x3=-(w0+w1x1+w2x2)/w3 (Plane eqn)
x1=np.linspace(X[:, 1].min(), X[:, 1].max(),30)
x2=np.linspace(X[:, 2].min(), X[:, 2].max(),30)
X1,X2=np.meshgrid(x1,x2)
X3=-(w[0]+w[1]*X1+w[2]*X2)/w[3]
ax.plot_surface(X1,X2,X3, color="orange", alpha=0.5)


ax.set_xlabel('Profile mean')
ax.set_ylabel('Profile standard deviation')
ax.set_zlabel('Profile kurtosis')

ax.set_title('Pulsar Classification')
ax.legend()
fig.savefig("results/decision_boundary.png",dpi=150, bbox_inches="tight")


# Plotting likelihood wrt iterations
fig2=plt.figure()
plt.plot(np.array(L_tracker))
plt.xlabel("Iterations")
plt.ylabel("Log-likelihood")
plt.title("Log-Likelihood vs #iterations")
plt.grid()

fig2.savefig("results/log_likelihood.png",dpi=150, bbox_inches="tight")
plt.show()
