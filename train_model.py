import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
train_df = pd.read_csv("/Users/kmohaneesh/Desktop/ML projects/train.csv")
X = train_df[["GrLivArea", "BedroomAbvGr", "FullBath"]]
y = train_df["SalePrice"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)
print("Model saved as model.pkl")
