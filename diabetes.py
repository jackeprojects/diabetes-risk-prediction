from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


# 1. Understand the task
# Question: A clinic wants to find women at risk of diabetes, so they
# can be tested earlier. Can we predict from measurements like glucose,
# BMI and age whether a woman has diabetes?
#
# y is "outcome" (1 = diabetes, 0 = no diabetes).
# This is supervised classification: the data has the answer for every
# row, and the answer is a category.
#
# The model can be wrong in two ways:
# - It says "diabetes" but she is healthy. She gets an extra test that
#   shows she is fine. It costs time and some worry, but it is easy to fix.
# - It says "no diabetes" but she has it. She is not tested and the
#   diabetes can go untreated for a long time, which is dangerous.
#
# The second mistake is worse, because it works against the clinic's goal
# of finding patients early. So recall for diabetes = 1 matters more than
# accuracy.


DATA = Path(__file__).parent
diabetes_raw = pd.read_csv(DATA / "diabetes.csv")
diabetes = diabetes_raw.copy()


# 2. Clean the data
# Look at the data before changing anything
print(diabetes.shape)  # 768 rows, 9 columns
diabetes.info()
print(diabetes.duplicated().sum())
print(diabetes.describe())
print((diabetes[["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]] == 0).sum())
print(diabetes.loc[diabetes["blood_pressure"] != 0, "blood_pressure"].nsmallest(10))
print(diabetes["skin_thickness"].nlargest())

# Findings:
# - There are no missing values, no duplicate rows, and every column is
#   a number.
# - Hidden problem: some columns have 0 where 0 is impossible, which
#   means the value was not measured.
# - Zeros per column: glucose 5, bmi 11, blood_pressure 35,
#   skin_thickness 227, insulin 374.
# - Some maximum values are very high. skin_thickness 99 stands alone
#   (the next highest is 63), so it is probably a recording error. The
#   others (for example insulin 846) are unusual but possible.
# - The lowest real blood_pressure values are 24, 30, 30, 38 and 40.
#   They go down gradually, so there is no clear gap. 24 is almost
#   impossible, so I remove it. 30 to 40 are very low but possible, so I
#   keep them.

# Remove the rows with zeros in glucose, bmi and blood_pressure. They are
# not many, and losing a few rows is better than guessing a real
# measurement. Also remove the 2 rows with almost impossible values,
# skin_thickness 99 and blood_pressure 24, which are probably recording
# errors.
rows_to_keep = (
    (diabetes["glucose"] != 0) &
    (diabetes["blood_pressure"] > 24) &
    (diabetes["skin_thickness"] < 99) &
    (diabetes["bmi"] != 0)
)
diabetes = diabetes[rows_to_keep]
print(diabetes.shape)  # 722 rows, 9 columns (removed 46)

# Replace the zeros in skin_thickness and insulin with the median of the
# real (non-zero) values. These columns have many zeros (227 and 374),
# so removing the rows would throw away too much data. The median is
# better than the mean because a few large values pull the mean up.
for col in ["skin_thickness", "insulin"]:
    col_median = diabetes[col].loc[diabetes[col] != 0].median()
    diabetes[col] = diabetes[col].replace(0, col_median)
    print(col, col_median)

# Check: the minimum of the 5 columns should now be above 0.
print(diabetes.describe())
print(diabetes.shape)  # 722 rows, 9 columns


# 3. Explore with charts
# Chart 1: how strongly each feature is correlated with diabetes
correlation = diabetes.corr()["outcome"].drop("outcome").sort_values()
print(correlation)

plt.barh(correlation.index, correlation)
plt.xlabel("correlation with outcome")
plt.ylabel("feature")
plt.title("Correlation of each feature with diabetes")
plt.tight_layout()
plt.savefig(DATA / "feature_ranking.png")
plt.close()

# Takeaway: glucose has the strongest correlation with diabetes (0.49),
# followed by BMI (0.30) and age (0.24). Blood pressure (0.17) and
# family history (0.19) have the weakest. All correlations are positive,
# so a higher value goes together with diabetes being more common.
# A correlation shows how closely a feature follows the outcome in a
# straight line, not that it causes it. Insulin and skin_thickness have
# many filled-in values, so their numbers are less reliable.

# Chart 2: how many women have diabetes and how many don't
outcome_count = diabetes["outcome"].value_counts().sort_index()
print(outcome_count)

plt.bar(["no diabetes (0)", "diabetes (1)"], outcome_count)
plt.xlabel("outcome")
plt.ylabel("number of women")
plt.title("Women with and without diabetes")
plt.savefig(DATA / "outcome_count.png")
plt.close()

# Takeaway: 248 of the women have diabetes (34%) and 474 do not, so
# there are about twice as many women without diabetes as with.

# Chart 3: Share of women with diabetes in each age group.
age_groups = pd.cut(diabetes["age"],
                    bins=[20, 29, 39, 49, 81],
                    labels=["21-29", "30-39", "40-49", "50-81"])
print(age_groups.isna().sum())  # 0, so every woman is in a group
print(age_groups.value_counts().sort_index())

share_by_age = diabetes.groupby(age_groups)["outcome"].mean()
print(share_by_age)

plt.plot(share_by_age.index, share_by_age * 100, marker="o")
plt.xlabel("age group")
plt.ylabel("share with diabetes (%)")
plt.title("Diabetes by age group")
plt.ylim(0, 100)
plt.savefig(DATA / "diabetes_by_age.png")
plt.close()

# Takeaway: the share with diabetes is lowest in the 21-29 group (21%)
# and much higher in the 30-39 group (45%) and the 40-49 group (54%). It
# is 48% in the 50-81 group, a small drop, but that group has only 85
# women, so it is not clear that the share really falls. This shows an
# association between age and diabetes in these women, not a cause.


# 4. Prepare the data for a model
X = diabetes.drop(columns="outcome")
y = diabetes["outcome"]

# All the columns are numbers so no one-hot encoding is needed.
X_train, X_test,y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(X_train.shape, X_test.shape)

# X_train has (577, 8)
# X_test has (145, 8)

# None of the features are calculated from the outcome, and a clinic can
# measure or ask about all of them at a visit, so all stay in X.
# glucose needs a note: diabetes is diagnosed from a glucose test,
# so it will inflate the test results


# 5. Train a baseline
baseline = make_pipeline(StandardScaler(), LogisticRegression())
baseline.fit(X_train, y_train)

print(baseline.score(X_train, y_train))

print(baseline.score(X_test, y_test))

base_predict = baseline.predict(X_test)

print(recall_score(y_test, base_predict))

# Baseline train accuracy is 0.78
# Baseline test accuracy is 0.75
# Baseline test recall is 0.60


# 6. Compare more models
# Decision tree model
for depth in [3, 10]:
    dectree_model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dectree_model.fit(X_train, y_train)

    print(dectree_model.score(X_train, y_train))

    print(dectree_model.score(X_test, y_test))

    dectree_predict = dectree_model.predict(X_test)

    print(recall_score(y_test, dectree_predict))

# DecisionTree train accuracy when max_depth is 3 is 0.77
# DecisionTree test accuracy when max_depth is 3 is 0.72
# DecisionTree test recall when max_depth is 3 is 0.30

# DecisionTree train accuracy when max_depth is 10 is 0.93
# DecisionTree test accuracy when max_depth is 10 is 0.66
# DecisionTree test recall when max_depth is 10 is 0.42

# The model with deeper depth (10), overfits 0.93 on the training
# data but only 0.66 on the test data

# k-NN model
for k in [5, 15]:
    knn_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn_model.fit(X_train, y_train)

    print(knn_model.score(X_train, y_train))

    print(knn_model.score(X_test, y_test))

    knn_predict = knn_model.predict(X_test)

    print(recall_score(y_test, knn_predict))

# KNeighbors train accuracy when n_neighbors is 5 is 0.83
# KNeighbors test accuracy when n_neighbors is 5 is 0.70
# KNeighbors test recall when n_neighbors is 5 is 0.46

# KNeighbors train accuracy when n_neighbors is 15 is 0.80
# KNeighbors test accuracy when n_neighbors is 15 is 0.74
# KNeighbors test recall when n_neighbors is 15 is 0.50

# A larger k overfits less, the gap
# is 0.06 when k is 15 and 0.13 when k is 5

model_results = pd.DataFrame({
    "model": ["baseline",
              "tree depth=3",
              "tree depth=10",
              "k-NN k=5",
              "k-NN k=15"],
    "train_accuracy": [0.78, 0.77, 0.93, 0.83, 0.80],
    "test_accuracy": [0.75, 0.72, 0.66, 0.70, 0.74],
    "test_recall": [0.60, 0.30, 0.42, 0.46, 0.50]
})
model_results["gap"] = (model_results["train_accuracy"] - model_results["test_accuracy"]).round(2)
print(model_results)

# The baseline has the highest test accuracy (0.75) and recall (0.60)
# and the smallest gap (0.03), so no other model beats it.


# 7. Evaluate the right way
print(confusion_matrix(y_test, base_predict))

# Baseline confusion matrix (rows are the real outcomes, columns are
# the guesses): 79 women without diabetes were correctly guessed and
# 16 got a false alarm. 30 women with diabetes were caught, but 20
# were missed.

print((y_test == 0).mean())

# A model that always says "no diabetes" is right for 0.66 of the women
# and catches nobody (recall 0). The baseline (0.75) beats it by about
# 0.10 in accuracy and has a recall of 0.60. The deep tree has
# the same accuracy (0.66) as always guessing "no diabetes".

# The deep tree overfits clearly (gap 0.27), and k-NN with k = 5
# overfits a bit (gap 0.13). The other models have gaps of 0.06 or
# less.

# The baseline is the best model: it has the highest test accuracy
# (0.75) and recall (0.60) and the smallest gap (0.03).