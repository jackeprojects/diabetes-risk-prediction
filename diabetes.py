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