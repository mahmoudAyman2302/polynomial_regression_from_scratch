import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import linear_model, metrics
from itertools import combinations_with_replacement

#from lab 5
def featureScaling(X, a, b):
    X = np.array(X)
    Normalized_X = np.zeros((X.shape[0], X.shape[1]))
    for i in range(X.shape[1]):
        Normalized_X[:, i] = ((X[:, i] - min(X[:, i])) / (max(X[:, i]) - min(X[:, i]))) * (b - a) + a
    return Normalized_X


def poly_trans(X, degree):
    X = np.array(X)
    n_samples, n_features = X.shape
    res = [np.ones(n_samples)]

    for d in range(1, degree + 1):
        for c in combinations_with_replacement(range(n_features), d):
            new_feat = np.prod(X[:, c], axis=1)
            res.append(new_feat)

    return np.column_stack(res)


def mse_of_deg(degree, X_train, X_test, y_train, y_test):

    X_train_poly = poly_trans(X_train, degree)
    X_test_poly = poly_trans(X_test, degree)

    model = linear_model.LinearRegression()
    model.fit(X_train_poly, y_train)

    y_pred = model.predict(X_test_poly)
    mse = metrics.mean_squared_error(y_test, y_pred)
    return mse


data = pd.read_csv('dataset.csv')
data.dropna(inplace=True)


X = data[['Square Footage', 'Number of Occupants', 'Appliances Used']] # 3 features
Y = data['Energy Consumption']

X_scaled = featureScaling(X, 0, 1)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, Y, test_size=0.2, random_state=55)


mse_d1 = mse_of_deg(1, X_train, X_test, y_train, y_test)
mse_d2 = mse_of_deg(2, X_train, X_test, y_train, y_test)
mse_d3 = mse_of_deg(3, X_train, X_test, y_train, y_test)
mse_d4 = mse_of_deg(4, X_train, X_test, y_train, y_test)
mse_d5 = mse_of_deg(5, X_train, X_test, y_train, y_test)
mse_d6 = mse_of_deg(6, X_train, X_test, y_train, y_test)

print("MSE of degree <1>: "+str(mse_d1))
print("MSE of degree <2>: "+str(mse_d2))
print("MSE of degree <3>: "+str(mse_d3))
print("MSE of degree <4>: "+str(mse_d4))
print("MSE of degree <5>: "+str(mse_d5))
print("MSE of degree <6>: "+str(mse_d6))


degrees = [1, 2, 3, 4, 5, 6]
erors = [mse_d1, mse_d2, mse_d3, mse_d4, mse_d5, mse_d6]

plt.figure(figsize=(8, 5))
plt.plot(degrees, erors, marker='o', color='red')
plt.title('Polynomial Degree vs. mse Error')
plt.xlabel('#Degree')
plt.ylabel('Mean Squared Error ($MSE$)')
plt.grid(True)
plt.show()
