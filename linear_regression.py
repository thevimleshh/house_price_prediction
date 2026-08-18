import pandas as pd
data={"student_hours":[1,2,3,4,5,6,7,8],
      "marks":[12,14,16,18,20,22,24,26]
      }
df=pd.DataFrame(data)
from sklearn.model_selection import train_test_split
X=df[["student_hours"]]
y=df["marks"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("x train:",X_train)
print("x test:",X_test)
print("y train:",y_train)
print("y test:",y_test)

from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,y_train)
print("model trained successfully")
predic=model.predict(X_test)
print("precticted value:",predic)
score=model.score(X_test,y_test)
print("score:",score)
print("coefficient",model.coef_)
print("intercept:",model.intercept_)
from sklearn.metrics import mean_absolute_error
mae=mean_absolute_error(y_test,predic)
print("mean absolute error:",mae)
from sklearn.metrics import mean_squared_error
mse=mean_squared_error(y_test,predic)
import numpy as np
rmse=np.sqrt(mse)
print("mse",mse)
print("rmse",rmse)
#graph 
import matplotlib.pyplot as plt
plt.scatter(X_test,y_test)
plt.plot(X_test,predic)
plt.xlabel("student hours")
plt.ylabel("marks")
plt.title("actual vs predicted Makrs")
plt.savefig("actual_vs_prediced.png")
plt.show()
