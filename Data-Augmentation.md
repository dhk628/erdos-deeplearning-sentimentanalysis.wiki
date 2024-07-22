# 1. Testing with Logistic Regression

We use ``nlpaug`` to augment our text data. There are many methods of augmenting textual data, and we will choose the best one by running the data augmentation 10 times, then using logistic regression. Note that without data augmentation, logistic regression gives an accuracy of 0.5678627145085804.

## 1.1 Character Augmentation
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

## 1.2 Word Augmentation

### 1.2.1 Spelling augmenter

```python
aug = naw.SpellingAug(aug_max=1)
```
Accuracy: 0.554602

### 1.2.2 Word embeddings augmenter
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

### 1.2.3 Contextual word embeddings augmenter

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

### 1.2.4 Synonym augmenter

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

### 1.2.5 Random word augmenter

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

### 1.2.6 Split augmenter

```python
aug = naw.SplitAug(
    aug_max=1,
)
```
Accuracy: 0.549142

## 1.3 Summary

The best performing augmenter was the synonym augmenter using wordnet, so we will use this in the next sections.

# 2. FNN with One Layer (Regular Classification)

## 2.1. Tuning Learning Rate

Using 100 max epochs, we get:

learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-1 | 0.519983 | 5 | 0.546802 | 2 | 0.508036 | 0.502340

## 2.2 Tuning Optimizer

## 2.3 Tuning Batch Size

## 2.4 Tuning Number of Neurons

## 2.5 Tuning Dropout and Regularization