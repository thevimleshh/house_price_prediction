import pandas as pd
data={"student_hours":[1,2,3,4,5,6,7,8],
      "marks":[12,14,16,18,20,22,24,26]
      }
df=pd.DataFrame(data)
from sklearn.model_selection import train_test_split
X=df[["student_hours"]]
y=df["marks"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
#print("x train:",X_train)
#print("x test:",X_test)
#print("y train:",y_train)
#print("y test:",y_test)

from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,y_train)
#print("model trained successfully")
predict=model.predict([[10]])
print("precticted value:",predict)
score=model.score(X_test,y_test)
print("score:",score)
print("coefficient",model.coef_)
print("intercept:",model.intercept_)
