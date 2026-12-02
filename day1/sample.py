#LINEAR REGRESSION ALGORITHM

import pandas as pd
from sklearn.linear_model import LinearRegression
# create dataset
data={
    "experiance":[1,2,3,4,5],
    "salary":[10000,15000,20000,25000,30000]
}
df=pd.DataFrame(data)
print(df)

# seperate fetures and target
x_train=df[["experiance"]]  #input
y_train=df["salary"]   #target

# train the model

model=LinearRegression()
model.fit(x_train,y_train)   #fit() method trains the model using the provided data.

#make prediction

prediction=model.predict(
    pd.DataFrame({"experiance":[6]})
)

print(prediction)