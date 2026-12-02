# predict an employee salary based on years of experience
# by using LINEAR REGRESSION ALGORITHM

#import libraies

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


#create dataset

data={"experience":[1,2,3,4,5,6,7,8,9,10],
      "salary": [
        20000, 25000, 30000, 35000, 40000,
        45000, 50000, 55000, 60000, 65000
    ]}

df=pd.DataFrame(data)

print(df)

#seperate x and y

x=df[["experience"]]     # indipendent variable
y=df[["salary"]]         # dependent variable

#split the datasets
X_train, X_test, y_train, y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

#create model

model=LinearRegression()

#train model
model.fit(X_train,y_train)

#check the model parameters

print("intercept:",model.intercept_)
print("coeffiecent",model.coef_)


#make prediction

y_pred=model.predict(X_test)

print("Actual valuas:", y_test.values)

print("predicted values:",y_pred)

# evaluate the  model

mse=mean_squared_error(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# vizualize the regression line


plt.plot(
    x,
    model.predict(x),
    color="red",
    label="Regression Line"
)
plt.xlabel("Experience (Years)")
plt.ylabel("Salary")

plt.title("Linear Regression")

plt.legend()
# plt.show()



#predict new employee salary

new_emp=pd.DataFrame({"experience":[6]})

prediction=model.predict(new_emp)

print("predicted salary:", prediction[0])
