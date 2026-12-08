from pathlib import Path
import pandas as pd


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