# Spam or not spam?

GPT-2 is built to continue text. I gave it a new job: sorting text messages. I swapped its output layer for a two-way choice and retrained only the last few layers. On 300 messages it had never seen, it got **95.67%** right.

[**Open the notebook**](Fine_tuned_LLM_classification_model.ipynb)

## Results

| | Before training* | After training |
|---|---|---|
| Training set | 46.25% | 97.21% |
| Validation set | 45.00% | 97.32% |
| **Test set** | **48.75%** | **95.67%** |

*Before training is a quick check on 80 messages from each set. After training uses every message in each set.

| Loss | Accuracy during training |
|---|---|
| ![Loss falls steeply, then levels off near zero](download_2.png) | ![Accuracy climbs from about 70% to nearly 100%](download_3.png) |

The accuracy chart looks a little better than the final table because it checks only 40 messages at a time.

## How it works

1. **Data:** the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) has 4,825 normal messages and 747 spam. I kept all the spam and an equal number of normal ones.
2. **Split:** 1,045 messages for training, 149 for validation and 300 for the final test.
3. **Model:** GPT-2 (124M) with a new two-way output layer. Everything is frozen except that layer, the last transformer block and the final normalization layer.
4. **Decision:** the model reads the whole message, and the output at the last token decides.
5. **Training:** 5 epochs with AdamW, a learning rate of 0.00005 and batches of 8. It took 8.83 minutes.

## What to keep in mind

- **The test set is half spam.** Real inboxes aren't, so expect different numbers there. I haven't measured how often it would flag a normal message by mistake.
- The messages are old SMS texts in English. Today's scams look different.
- There's no comparison with a simpler method, such as word counts with logistic regression. That would be a good next step.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Fine_tuned_LLM_classification_model.ipynb
```

The notebook downloads the messages and GPT-2's weights (about 500 MB). `gpt_model.py` is the model from my [GPT from scratch](https://github.com/Aishwarya-chen11/Build-LLM-architecture-from-scratch) project, and `gpt_download3.py` fetches the weights.

## Credit

Built while working through Sebastian Raschka's book [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch). Much of the code follows the book's, which is under the [Apache License 2.0](https://github.com/rasbt/LLMs-from-scratch/blob/main/LICENSE.txt), with my changes.
