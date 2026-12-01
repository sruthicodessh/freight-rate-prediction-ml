import pandas as pd

train = pd.read_csv("D:\\coding1\\Frieight_rate_prediction\\data\\train-test.csv")
validation = pd.read_csv("D:\\coding1\\Frieight_rate_prediction\\data\\validation.csv")


# print("Training shape:", train.shape)
# print("Validation shape:", validation.shape)

# print("\nColumn information:")
# print(train.info())

# print("\nMissing values:")
# print(train.isnull().sum())

# print("\nDuplicate rows:", train.duplicated().sum())

# print("\nNumerical statistics:")
# print(train.describe().T)

# print("\nCategorical statistics:")
# print(train.describe(include="object").T)

negative_weights = train[train["weight"] < 0]


# print("Negative weights:", len(negative_weights))
# print(negative_weights.head())

