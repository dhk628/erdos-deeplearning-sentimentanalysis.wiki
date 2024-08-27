# 1. Selecting k Best Features

We use `SelectKBest` in `sklearn`.
We use logistic regression to see how many features are sufficient, using the entire train set as training data and the dev set as the test set.

| $k$  | Accuracy |
|------|----------|
| 1024 | 52.4%    |
| 512  | 51.9%    |
| 256  | 50.7%    |
| 128  | 49.1%    |
| 64   | 45.7%    |
| 32   | 44.5%    |
| 16   | 44.0%    |
| 8    | 42.5%    |
| 4    | 42.5%    |
| 2    | 40.7%    |

There is a noticeable decrease in accuracy when going from 128 features to 64 features, so using 128 (or more) features seems like a good idea. We will proceed with the best 128 features.

# 2. FNN

This is work in progress