## Stanford Sentiment Treebank with 5 labels (SST-5)

The [SST-5](https://paperswithcode.com/dataset/sst-5), or Stanford Sentiment Treebank with 5 labels, is a dataset utilized for sentiment analysis. It contains 11,855 individual sentences sourced from movie reviews, along with 215,154 unique phrases from parse trees. These phrases are annotated by three human judges and are categorized as negative, somewhat negative, neutral, somewhat positive, or positive. This fine-grained labeling is what gives the dataset its name, SST-5.

According to the [leader board](https://paperswithcode.com/sota/sentiment-analysis-on-sst-5-fine-grained/), the highest accuracy on the test set is 59.8, but more interestingly, the model that obtained 5th rank with accuracy of 55.5 only used BERT Large model with dropouts. The purpose of our project is to see if we can achieve to be in top 5 of the leader board by hyperparameter tuning (on learning rate and hyperparameters of Adam optimizer) and fine-tuning.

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

