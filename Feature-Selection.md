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

Let us first start with 64 neurons and a batch size of 32.

## 2.1. Tuning learning rate and $\beta$

### 2.1.1. Manual search

Using 1000 max epochs, we get:

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy | lowest validation loss | lowest validation loss epoch
--|--|--|--|--|--
1e-2 | 35  | 51  | 76  | 1.007873 | 5
1e-3 | 207 | 347 | 502 | 1.000723 | 46 
1e-4 | N/A | N/A | N/A | 1.001182 | 343
1e-5 | N/A | N/A | N/A | 1.022359 | 1000