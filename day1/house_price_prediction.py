import pandas as pd
data = {
    'Area': [1200, 1500, 1800, 2000, 1000,
             2200, 2500, 1600, 1400, 1900,
             1100, 2100, 1700, 2300, 2600,
             1300, 2400, 1550, 1950, 2800],

    'Bedrooms': [2, 3, 3, 4, 2,
                 4, 4, 3, 2, 3,
                 2, 4, 3, 4, 5,
                 2, 4, 3, 3, 5],

    'Bathrooms': [1, 2, 2, 3, 1,
                  3, 3, 2, 2, 2,
                  1, 3, 2, 3, 4,
                  1, 3, 2, 2, 4],

    'Age': [10, 5, 8, 3, 15,
            4, 2, 7, 12, 6,
            20, 3, 9, 5, 2,
            18, 4, 6, 8, 1],

    'Parking': [1, 1, 2, 2, 0,
                2, 2, 1, 1, 2,
                0, 2, 1, 2, 2,
                1, 2, 1, 2, 2],

    'Price': [35, 45, 55, 70, 28,
              75, 90, 50, 40, 60,
              25, 80, 52, 85, 100,
              32, 88, 48, 62, 110]
}

df = pd.DataFrame(data)

# print(df)

#EDA
# print(df.head())

# print(df.shape)

# print(df.info())

# print(df.describe())

# print(df.isnull().sum())

# print(df.duplicated().sum())
#split data
X = df.drop('Price', axis=1)

y = df['Price']

# print(X.head())

# print(y.head())

#train test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# print("Training data:", X_train.shape)

# print("Testing data:", X_test.shape)

#build liniar ligression model
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,y_train)
# print("model training completed")

#make prediction

# y_pred=model.predict(X_test)
y_pred = model.predict(X_test)

print("Actual Prices:")
print(y_test.values)

print("Predicted Prices:")
print(y_pred)