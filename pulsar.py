import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df=pd.read_csv("dataset/pulsar_detection.csv")

y=df["class"].values
X=df[['Profile_mean', 'Profile_stdev', 'Profile_kurtosis']].values

# Scatter ploy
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

ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], color="blue", label='Pulsar')
ax.scatter(X0[:, 0], X0[:, 1], X0[:, 2], color="green", label='Non-pulsar')

# Training model



ax.set_xlabel('Profile Mean')
ax.set_ylabel('Profile Stdev')
ax.set_zlabel('Profile Kurtosis')

ax.set_title('3D Pulsar Classification')
ax.legend()

plt.show()
