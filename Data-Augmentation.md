We use ``nlpaug`` to augment our text data. There are many methods of augmenting textual data, and we will choose the best one by looking at the cosine similarity after vectorizing. We'd ideally want the highest cosine similarities without having any duplicate vectors.

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-uncased',
    action="substitute",
    device='cuda',
)
```
Mean : 0.897493
Std : 0.047344
Max: 0.997930
Min: 0.702553
Dup: 0

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-uncased',
    action="substitute",
    device='cuda',
    aug_p=0.1,
)
```
Mean : 0.955303
Std : 0.035069
Max: 1.000000
Min: 0.754478
Dup: 0

```python
aug = naw.ContextualWordEmbsAug(
    model_path='bert-base-uncased',
    action="substitute",
    device='cuda',
    aug_max=1,
    aug_min=1
)
```
Mean : 0.976179
Std : 0.033449
Max: 1.000000
Min: 0.758828
Dup: 0