## Stanford Sentiment Treebank with 5 labels (SST-5)

The [SST-5](https://paperswithcode.com/dataset/sst-5), or Stanford Sentiment Treebank with 5 labels, is a dataset utilized for sentiment analysis. It contains 11,855 individual sentences sourced from movie reviews, along with 215,154 unique phrases from parse trees. These phrases are annotated by three human judges and are categorized as negative, somewhat negative, neutral, somewhat positive, or positive. This fine-grained labeling is what gives the dataset its name, SST-5. We shall also use the following terminology to mean the five categories:

* 5-star := positive 
* 4-star := somewhat positive
* 3-star := neutral
* 2-star := somewhat negative
* 1-star := negative

According to the [leader board](https://paperswithcode.com/sota/sentiment-analysis-on-sst-5-fine-grained/), the highest accuracy on the test set is 59.8, but more interestingly, the model that obtained 5th rank with accuracy of 55.5 only used BERT Large model with dropouts. The purpose of our project is to see if we can achieve to be in top 5 of the leader board by hyperparameter tuning (on learning rate and hyperparameters of Adam optimizer) and fine-tuning.

The following are basic preparatory codes:

### 1. Storing data into text files

```
import pytreebank # API version for SST-5 from https://pypi.org/project/pytreebank/
import sys
import os

dataset = pytreebank.load_sst()
out_path = os.path.join('sst_{}.txt')

for category in ['train', 'test', 'dev']:
    with open(out_path.format(category), 'w+') as outfile:
        for item in dataset[category]:
            outfile.write("__label__{}\t{}\n".format(
                item.to_labeled_lines()[0][0] + 1,
                item.to_labeled_lines()[0][1]
            ))
```

* Number of training data: 8544
* Number of validation data: 1101
* Number of test data: 2210

### 2. Making data frames

```
import pandas as pd
from tqdm import tqdm
from tqdm import trange

df_train = pd.read_csv("sst_train.txt", sep="\t", header=None, names=['label','text'], encoding='latin-1')
df_train['label'] = df_train['label'].str.replace("__label__","")

df_dev = pd.read_csv("sst_dev.txt", sep="\t", header=None, names=['label','text'], encoding='latin-1')
df_dev['label'] = df_dev['label'].str.replace("__label__","")

df_test = pd.read_csv("sst_test.txt", sep="\t", header=None, names=['label','text'], encoding='latin-1')
df_test['label'] = df_test['label'].str.replace("__label__","")
```

### 3. Vectorizing sentences using a pretrained GTE model

```
from sentence_transformers import SentenceTransformer

# function that vectorizes a sentence

def get_sentence_embedding(text, sentence_model):
    if not text.strip(): 
    #.strip() gets rid of new lines
        print("Attempted to get embedding for empty text.")
        return []

    embedding = sentence_model.encode(text)

    return embedding.tolist()

# Loading pretrained GTE model for generating sentence embeddings
gte_model = SentenceTransformer('thenlper/gte-large')

tqdm.pandas()
df_train['vector_gte'] = df_train['text'].progress_apply(lambda x: get_sentence_embedding(x, gte_model))
df_dev['vector_gte'] = df_dev['text'].progress_apply(lambda x: get_sentence_embedding(x, gte_model))
df_test['vector_gte'] = df_test['text'].progress_apply(lambda x: get_sentence_embedding(x, gte_model))

df_train['label'] = df_train['label'].astype(int)
df_dev['label'] = df_dev['label'].astype(int)
df_test['label'] = df_test['label'].astype(int)

df_train.to_parquet("SST-5_train_gte.parquet")
df_dev.to_parquet("SST-5_validation_gte.parquet")
df_test.to_parquet("SST-5_test_gte.parquet")
```

Of course, once we save the files as above, we just load them instead of generating them again:
```
df_train = pd.read_parquet("SST-5_train_gte.parquet")
df_dev = pd.read_parquet("SST-5_validation_gte.parquet")
df_test = pd.read_parquet("SST-5_test_gte.parquet")
```

### 4. Fine-tuning pretrained GTE model: random under-sampling

```
# texts[0] contains label 1
# ...
# texts[4] contains label 5

texts = []

for i in range(5):
    texts.append( df_train[df_train['label'] == i+1]['text'].tolist() )
```

* Number of 1-star ratings: 1092
* Number of 2-star ratings: 2218
* Number of 3-star ratings: 1624
* Number of 4-star ratings: 2322
* Number of 5-star ratings: 1288

**Remark**. For fine-tuning, we reduce the bias in the amount of training data, we random under-sample as follows:

```
import random
random.seed(100) # setting the random seed

sampled_texts = []
for i in range(5):
    sampled_texts.append(random.sample(texts[i], 1092))
```

* Number of 1-star rating samples: 1092
* Number of 2-star rating samples: 1092
* Number of 3-star rating samples: 1092
* Number of 4-star rating samples: 1092
* Number of 5-star rating samples: 1092

### 5. Fine-tuning pretrained GTE model: creating dataset

```
from datasets import Dataset
from datasets import concatenate_datasets # https://huggingface.co/docs/datasets/

# creating anchor-positive dataset that separates rating 5 from rating 1
# 1092 / 2 = 546

dataset_5_from_1_first = Dataset.from_dict({
    'anchor': sampled_texts[4][:546], # index 4 means rating 5
    'positive': sampled_texts[4][546:],
    'negative': sampled_texts[0][:546] # index 0 means rating 1
})

dataset_5_from_1_second = Dataset.from_dict({
    'anchor': sampled_texts[4][:546],
    'positive': sampled_texts[4][546:],
    'negative': sampled_texts[0][546:]
})

# creating anchor-positive dataset that separates rating 5 from rating 2
# 1092 / 2 = 546

dataset_5_from_2_first = Dataset.from_dict({
    'anchor': sampled_texts[4][:546],
    'positive': sampled_texts[4][546:],
    'negative': sampled_texts[1][:546] # idx 1 means rating 2
})

dataset_5_from_2_second = Dataset.from_dict({
    'anchor': sampled_texts[4][:546],
    'positive': sampled_texts[4][546:],
    'negative': sampled_texts[1][546:] # idx 1 means rating 2
})

# creating anchor-positive dataset that separates rating 1 from rating 5
# 1092 / 2 = 546

dataset_1_from_5_first = Dataset.from_dict({
    'anchor': sampled_texts[0][:546],
    'positive': sampled_texts[0][546:],
    'negative': sampled_texts[4][:546]
})

dataset_1_from_5_second = Dataset.from_dict({
    'anchor': sampled_texts[0][:546],
    'positive': sampled_texts[0][546:],
    'negative': sampled_texts[4][546:]
})

# creating anchor-positive dataset that separates rating 1 from rating 4
# 1092 / 2 = 546

dataset_1_from_4_first = Dataset.from_dict({
    'anchor': sampled_texts[0][:546],
    'positive': sampled_texts[0][546:],
    'negative': sampled_texts[3][:546]
})

dataset_1_from_4_second = Dataset.from_dict({
    'anchor': sampled_texts[0][:546],
    'positive': sampled_texts[0][546:],
    'negative': sampled_texts[3][546:]
})
```

We then concatenate datasets:
```
train_dataset = concatenate_datasets(
    [
        dataset_5_from_1_first,
        dataset_5_from_1_second,
        dataset_5_from_2_first,
        dataset_5_from_2_second,
        dataset_1_from_5_first,
        dataset_1_from_5_second,
        dataset_1_from_4_first,
        dataset_1_from_4_second
    ])
```

### 6. Fine-tuning pretrained GTE model: freezing and unfreezing some fully connected layers

`auto_model = gte_model._first_module().auto_model`

![image](https://github.com/user-attachments/assets/d06ee106-e581-460e-8457-01be15772d04)

**Freezing**:
```
for name, param in auto_model.named_parameters():
    param.requires_grad = False
```

***Unfreezing**:
```
for name, param in auto_model.named_parameters():
    for i in range(20, 24):
        if name == f'encoder.layer.{i}.output.dense.weight':
            param.requires_grad = True
        elif name == f'encoder.layer.{i}.output.dense.bias':
            param.requires_grad = True
        elif name == f'encoder.layer.{i}.intermediate.dense.weight':
            param.requires_grad = True
        elif name == f'encoder.layer.{i}.intermediate.dense.bias':
            param.requires_grad = True
```

### 7. Fine-tuning pretrained GTE model: training unfrozen layers
```
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from sentence_transformers.training_args import BatchSamplers

# https://www.sbert.net/docs/sentence_transformer/training_overview.html

loss = losses.MultipleNegativesRankingLoss(gte_model)

# https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss
# https://arxiv.org/pdf/1705.00652 -- Section 4.4

# https://www.sbert.net/docs/package_reference/sentence_transformer/training_args.html#sentence_transformers.training_args.SentenceTransformerTrainingArguments

args = SentenceTransformerTrainingArguments(
    # Required parameter:
    output_dir="models/fine_tuned_gte",

    # Optional training parameters:
    num_train_epochs=3, # default 3
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5, # default 5e-5
    warmup_ratio=0.1, # Ratio of total training steps used for a linear warmup from 0 to learning_rate
    fp16=True,  # Set to False if you get an error that your GPU can't run on FP16
    bf16=False,  # Set to True if you have a GPU that supports BF16
    batch_sampler=BatchSamplers.NO_DUPLICATES  # MultipleNegativesRankingLoss benefits from no duplicate samples in a batch
)

trainer = SentenceTransformerTrainer(
    model = gte_model,
    train_dataset=train_dataset,
    loss=loss,
    args=args
)

trainer.train() # fine-tuning happens here

trainer.save_model('./fine_tuned_gte_august22') # save the model
```

**Remark**. After saving, we can just run the following without training again:
`fine_tuned_model = SentenceTransformer('./fine_tuned_gte_august22')`

```
# fine-tuned vectorization:

df_train['vector_ft'] = df_train['text'].progress_apply(lambda x: get_sentence_embedding(x, fine_tuned_model))
df_dev['vector_ft'] = df_dev['text'].progress_apply(lambda x: get_sentence_embedding(x, fine_tuned_model))
df_test['vector_ft'] = df_test['text'].progress_apply(lambda x: get_sentence_embedding(x, fine_tuned_model))

# saving:

df_train.to_parquet("SST-5_train_august27.parquet")
df_dev.to_parquet("SST-5_validation_august27.parquet")
df_test.to_parquet("SST-5_test_august27.parquet")
```

**Remark**. After saving, we instead load as follows:
```
df_train = pd.read_parquet("SST-5_train_august27.parquet")
df_dev = pd.read_parquet("SST-5_validation_august27.parquet")
df_test = pd.read_parquet("SST-5_test_august27.parquet")
```