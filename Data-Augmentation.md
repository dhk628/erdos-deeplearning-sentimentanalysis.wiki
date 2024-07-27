# 1. Testing with Logistic Regression

We use ``nlpaug`` to augment our text data. There are many methods of augmenting textual data, and we will choose the best one by running the data augmentation 10 times, then using logistic regression. Note that without data augmentation, logistic regression gives an accuracy of 0.5678627145085804.

## 1.1. Character Augmentation
```python
aug = nac.OcrAug(
    aug_char_max=1, 
    aug_word_max=1
)
```
Accuracy: 0.566303

```python
aug = nac.KeyboardAug(
    aug_char_max=1, 
    aug_word_max=1
)
```
Accuracy: 0.564743

```python
aug = nac.RandomCharAug(
    action="insert", 
    aug_char_max=1, 
    aug_word_max=1
)
```
Accuracy: 0.568643

```python
aug = nac.RandomCharAug(
    action="substitute", 
    aug_char_max=1, 
    aug_word_max=1
)
```
Accuracy: 0.555382

```python
aug = nac.RandomCharAug(
    action="swap", 
    aug_char_max=1, 
    aug_word_max=1
)
```
Accuracy: 0.563963

```python
aug = nac.RandomCharAug(
    action="delete",
    aug_char_max=1,
    aug_word_max=1
)
```
Accuracy: 0.567083

## 1.2. Word Augmentation

### 1.2.1. Spelling augmenter

```python
aug = naw.SpellingAug(aug_max=1)
```
Accuracy: 0.554602

### 1.2.2. Word embeddings augmenter
```python
aug = naw.WordEmbsAug(
    model_type='word2vec',
    model=nmw.Word2vec(),
    action='substitute',
    aug_max=1,
)
```
Accuracy: 0.549922

```python
aug = naw.WordEmbsAug(
    model_type='glove',
    model=nmw.GloVe(),
    action='substitute',
    aug_max=1,
)
```
Accuracy: 0.549922

```python
aug = naw.WordEmbsAug(
    model_type='fasttext',
    model=nmw.Fasttext(),
    action='substitute',
    aug_max=1,
)
```
Accuracy: 0.549922

### 1.2.3. Contextual word embeddings augmenter

#### Bert

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-uncased',
    action="substitute",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.556162

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-uncased',
    action="insert",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.551482

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-cased',
    action="substitute",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.558502

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-cased',
    action="insert",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.558502

#### DistilBert

```python
aug = naw.ContextualWordEmbsAug(
    model_path='distilbert-base-uncased',
    action="substitute",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.560842

```python
aug = naw.ContextualWordEmbsAug(
    model_path='distilbert-base-uncased',
    action="insert",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.560842

```python
aug = naw.ContextualWordEmbsAug(
    model_path='distilbert-base-cased',
    action="substitute",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.567083

```python
aug = naw.ContextualWordEmbsAug(
    model_path='distilbert-base-cased',
    action="insert",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.559282

#### RoBERTa

```python
aug = naw.ContextualWordEmbsAug(
    model_path='roberta-base',
    action="substitute",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.554602

```python
aug = naw.ContextualWordEmbsAug(
    model_path='roberta-base',
    action="insert",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.553822

#### DistilRoBERTa

```python
aug = naw.ContextualWordEmbsAug(
    model_path='distilroberta-base',
    action="substitute",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.552262

```python
aug = naw.ContextualWordEmbsAug(
    model_path='distilroberta-base',
    action="insert",
    device='cuda',
    aug_max=1,
)
```
Accuracy: 0.553042

### 1.2.4. Synonym augmenter

```python
aug = naw.SynonymAug(
    aug_src='wordnet',
    aug_max=1,
)
```
Accuracy: 0.570983

```python
aug = naw.SynonymAug(
    aug_src='ppdb',
    model_path='data/ppdb/ppdb-2.0-s-all'
    aug_max=1,
)
```
Accuracy: 0.557722

### 1.2.5. Random word augmenter

```python
aug = naw.RandomWordAug(
    action="swap",
    aug_max=1,
)
```
Accuracy: 0.560842

```python
aug = naw.RandomWordAug(
    action="substitute",
    aug_max=1,
)
```
Accuracy: 0.553042

```python
aug = naw.RandomWordAug(
    action="delete",
    aug_max=1,
)
```
Accuracy: 0.563963

### 1.2.6. Split augmenter

```python
aug = naw.SplitAug(
    aug_max=1,
)
```
Accuracy: 0.549142

## 1.3. Summary

The best performing augmenter was the synonym augmenter using wordnet, so we will use this in the following sections.

# 2. FNN with One Layer (Regular Classification)

## 2.1. Tuning Learning Rate

Let $\gamma$ be the learning rate. Using 512 neurons, a batch size of 32, and 100 max epochs, we get:

learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-1 | 0.519983 | 5   | 0.546802 | 2  | 0.508036 | 0.502340
1e-2 | 0.955434 | 97  | 0.558502 | 2  | 0.954930 | 0.458658
1e-3 | 1.000000 | 43  | 0.556162 | 1  | 0.998487 | 0.484399
1e-4 | 0.996012 | 99  | 0.582683 | 3  | 0.996012 | 0.502340
1e-5 | 0.613316 | 100 | 0.588144 | 34 | 0.613316 | 0.570203

Even with data augmentation, we still have an overtraining issue. The training loss does not converge when $\gamma = 10^{-1}$. When $\gamma = 10^{-5},$ the training accuracy increases more slowly, but this may be more suitable for our needs to prevent the training accuracy to increase too quickly compared to the validation accuracy. Trying $\gamma = 10^{-6}$ with 500 max epochs, we get:
learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-6 | 0.589483 | 498 | 0.587363 | 202 | 0.589422 | 0.574103

So $\gamma = 10^{-6}$ seems too small.

We also have:

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy
--|--|--|--
1.00e-2 | 2   | 4   | 5
3.16e-3 | 2   | 3   | 4
1.00e-3 | 3   | 4   | 5
3.16e-4 | 5   | 9   | 12
1.00e-4 | 9   | 20  | 28
3.16e-5 | 25  | 59  | 82
1.00e-5 | 71  | 180 | 254
3.16e-6 | 216 | N/A | N/A

Considering the fact we already have an overfitting problem, $\gamma > 10^{-4}$ probably converges too quickly for our needs. Let us do a narrower search for $\gamma < 10^{-4},$ where the coefficients below are powers of $10^{\frac{1}{5}}.$

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy | highest validation accuracy | highest validation accuracy epoch
--|--|--|--|--|--
1.58e-4 | 7   | 14  | 19  | 0.585023 | 1
1.00e-4 | 9   | 20  | 28  | 0.582683 | 3
6.31e-5 | 13  | 30  | 42  | 0.585023 | 6
3.98e-5 | 19  | 47  | 65  | 0.583463 | 4
2.51e-5 | 30  | 73  | 103 | 0.585023 | 6
1.58e-5 | 46  | 117 | 103 | 0.586583 | 11
1.00e-5 | 71  | 178 | 254 | 0.588144 | 34
6.31e-6 | 111 | 283 | 404 | 0.588924 | 25
3.98e-6 | 172 | 442 | N/A | 0.588144 | 54
2.51e-6 | 271 | N/A | N/A | 0.588144 | 80
1.58e-6
1.00e-6

## 2.2. Tuning Optimizer

## 2.3. Tuning Batch Size

## 2.4. Tuning Number of Neurons

## 2.5 Tuning Dropout and Regularization