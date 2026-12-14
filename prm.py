import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score




df=pd.read_csv("messy .csv")

print("\n First Five Records:")
print(df.head())
print("\n Last Five Records:")
print(df.tail())

print("\n Dataset Shape:")
print(df.shape)

print("\n coumns Names:")
print(df.columns)

print("\n Dataset Information")
print(df.info())

print("\n statical Description:")
print(df.describe())

print("\nMisiing Values:")
print(df.isnull().sum())

print("\nDuplicated Records:")
print(df.duplicated().sum())

numeric_cols=[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignment_Marks",
    "Sleep_Hours",
    "Final_Marks"
]
# //convert columns into numeric frmt

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

#     # //handle missing values

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())


    print("\nmissing values after cleaning:")
    print(df.isnull().sum())

    # //INVALID STUDY HOUR

    print("Invaid study Hours:")
    print(df[df["Study_Hours"] <0])

    print("invalid Attendence:")
    print(df[(df["Attendance"] < 0) | (df["Attendance"] > 100)])

    print("Invalid final marks:")
    print(df[(df["Final_Marks"]<0)|(df["Final_Marks"]> 100)])

# #     # hitogram
    plt.figure(figsize=(8,5))
    sns.histplot(df['Final_Marks'],bins=10,kde=True)

    plt.title("Distribution of Fninal Scores ")
    plt.xlabel("final score")
    plt.ylabel("Number of students")
    plt.show()

# #     # //scatter plot
    plt.figure(figsize=(8,5))
    sns.scatterplot(x='Study_Hours',y='Final_Marks',data=df)
    plt.title("study hours vs final score")
    plt.xlabel("study hours")
    plt.ylabel("final score")
    plt.show()

# #     # /boxplot
    plt.figure(figsize=(8,5))
    sns.boxplot(y=df['Final_Marks'])
    plt.title("boxplot of final marks")
    plt.ylabel("final score")
    plt.show()

# # # attende  vs  final
plt.figure(figsize=(8,5))
sns.scatterplot(x="Attendance",y="Final_Marks",data=df)
plt.title("attendence vs final")
plt.xlabel("attendance")
plt.ylabel("Final score")
plt.show()

# # heatmap
numeric_cols = df.select_dtypes(include=['number'])
correlation_matrix=numeric_cols.corr()
plt.figure(figsize=(10,7))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("correlation Heatmap")
plt.show()

# # pairplot

selected_feature=[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignment_Marks",
    "Sleep_Hours",
    "Final_Marks",

]

sns.pairplot(df[selected_feature])
plt.show()

# data preprocessing
print("\n Missing values")
print(df.isnull().sum())

print("\n Duplicate Records")
print(df.duplicated().sum)


df=df.drop_duplicates()

# sepration

x=df[
    [
     "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignment_Marks",
        "Sleep_Hours",
        "Final_Marks",
    ]   
    
]

y=df["Final_Marks"]
print("\n Independed values (x) :")
print(x.head())

print("\n Dependend values(y): ")
print(y.head())


# # train test split

X = df[
    [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignment_Marks",
        "Sleep_Hours"
    ]
]

y = df["Final_Marks"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

print("x Train:", x_train.shape)
print("x Test:",x_test.shape)
print("Y Train:",y_train.shape)
print("Y Test:",y_test.shape)



# # feature scaling

scalar=StandardScaler()

x_train_scaled=scalar.fit_transform(x_train)
x_test_scaled=scalar.transform(x_test)
print("\nscaled Training Data:")
print(x_test_scaled[:5])

# # model builing



model = LinearRegression()
model.fit(x_train_scaled,y_train)
print("model trained successfully!")

# predict the final mark
y_pred=model.predict(x_test_scaled)
print("\n Actual Marks:")
print(y_test.values)

print("\n Predict Marks:")
print(y_pred)

# model evaluation



mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# data visualization

plt.figure(figsize=(8,5))
plt.scatter(y_test,y_pred)
plt.plot(
    [y_test.min(),y_test.max()],
    [y_test.min(),y_test.max()],
    linestyle='--'
)

plt.title("Actual Marks vs Predicted Marks")
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.show()

# Visualize Prediction Errors

errors = y_test - y_pred


plt.figure(figsize=(8,5))

sns.histplot(errors, bins=10, kde=True)

plt.title("Distribution of Prediction Errors")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")

plt.show()

# strongest relationship

correlation = df.select_dtypes(include='number').corr()

final_corr = correlation["Final_Marks"].drop("Final_Marks")

print("\nCorrelation with Final Marks:")

print(final_corr.sort_values(ascending=False))

strongest_feature = final_corr.abs().idxmax()

print("\nStrongest Related Feature:")
print(strongest_feature)

print("Correlation Value:")
print(final_corr[strongest_feature])

# Does increasing study hours improve examination marks?

study_corr = df["Study_Hours"].corr(df["Final_Marks"])

print("Study Hours Correlation:", study_corr)

# Are there any outliers in the dataset?


Q1 = df["Final_Marks"].quantile(0.25)

Q3 = df["Final_Marks"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Final_Marks"] < lower_limit) |
    (df["Final_Marks"] > upper_limit)
]

print("\nOutlier Records:")
print(outliers)

print("\nNumber of Outliers:")
print(len(outliers))

# model predict student marks

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)




print("\nFINAL PROJECT OBSERVATIONS")

print("1. The feature with the strongest correlation with Final_Marks is:", strongest_feature)

print("2. The correlation between Study_Hours and Final_Marks is:", study_corr)

print("3. The number of outliers in Final_Marks is:", len(outliers))

print("4. The Mean Absolute Error of the model is:", mae)

print("5. The R2 Score of the model is:", r2)

print("6. The model can be improved by collecting more data and selecting suitable features.")