# Other Embeddings

Most of the training in this project was done by first encoding text data into vectors using the `gte-large` embedding model, and then training a classifier using those vectors as input. However, in this page, we will use 3 other embedding models (`stella_en_1.5B_v5`, `stella_en_400M_v5`, `gte-Qwen2-1.5B-instruct`) and 1 fine-tuned embedding (using `stella_en_1.5B_v5` as a base model) to check if we would get significant differences in accuracy.

In all cases, we used a simplified version of the hyperparameter tuning done for the `gte-large`. Namely, we only varied the depth of the FNN, the width of each hidden layer, the dropout probabilities in between each layer, the learning rate, and the batch size. As before, we used the ASHA scheduler, but only used the Adam optimizer without tuning its parameters.

The hyperparameters were picked randomly as follows:
```
"depth": tune.choice([1, 2, 3, 4, 5]),
"l1": tune.choice([2 ** i for i in range(2, 9)]),
"l2": tune.choice([2 ** i for i in range(2, 9)]),
"l3": tune.choice([2 ** i for i in range(2, 9)]),
"l4": tune.choice([2 ** i for i in range(2, 9)]),
"l5": tune.choice([2 ** i for i in range(2, 9)]),
"d1": tune.uniform(0.0, 0.7),
"d2": tune.uniform(0.0, 0.7),
"d3": tune.uniform(0.0, 0.7),
"d4": tune.uniform(0.0, 0.7),
"d5": tune.uniform(0.0, 0.7),
"lr": tune.loguniform(1e-5, 1e-2),
"batch_size": tune.choice([8, 16, 32, 64, 128])
```
where each `l` represents the width of the layer, and `d` is the dropout rate of the inputs to the corresponding layer.

We trained 500 classifiers for a maximum of 70 epochs for each embedding model. Note that the confusion matrices are heavily concentrated around the diagonal, more specifically most classification errors are only off by 1 rating. Moreover, the best performing model had an accuracy of 58.6% compared to the 56.9% of the best performing model that used the `gte-large` embedding. 

## `stella_en_1.5B_v5`

Accuracy on test data: `0.577828`

Accuracy on test data (up to &#x00b1;1): `0.964706`

![Confusion Matrix](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/blob/main/codes/vinicius/images/stella_en_1.5B_v5_20240826_204329_7_test.png)

## `stella_en_1.5B_v5` (fine-tuned)

Accuracy on test data: `0.585973`

Accuracy on test data (up to &#x00b1;1): `0.968326`

![Confusion Matrix](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/blob/main/codes/vinicius/images/stella_en_1.5B_v5_20240820_233548_20240826_221650_24_test2.png)

## `stella_en_400M_v5`

Accuracy on test data: `0.571041`

Accuracy on test data (up to &#x00b1;1): `0.964253`

![Confusion Matrix](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/blob/main/codes/vinicius/images/stella_en_400M_v5_20240826_211432_11_test.png)

## `gte-Qwen2-1.5B-instruct`

Accuracy on test data: `0.565611`

Accuracy on test data (up to &#x00b1;1): `0.961991`

![Confusion Matrix](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/blob/main/codes/vinicius/images/gte-Qwen2-1.5B-instruct_20240826_215808_5_test.png)
