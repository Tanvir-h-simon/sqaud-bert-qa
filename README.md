# Question Answering with BERT on SQuAD v1.1

Fine-tuning `bert-base-uncased` for **extractive question answering** on the Stanford Question Answering Dataset (SQuAD v1.1). Given a question and a context paragraph, the model finds the exact span of text in the context that answers the question.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1WgVOfLn_i32TZ4s2Fz5rQbbZtxJfL7CY)

## Results

| Metric | Score |
|---|---|
| Exact Match | **81.07** |
| F1 | **88.42** |

Evaluated on the full SQuAD v1.1 validation set (10,570 questions).

### Custom questions

| Question | Model answer |
|---|---|
| Who developed the theory of relativity? | albert einstein |
| Which car company has its headquarters in Ingolstadt? | audi |
| What sweet is Cumilla famous for? | rasmalai |
| How far is Cumilla from Dhaka? | 100 kilometres |

## Dataset

[SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad): 87,599 training and 10,570 validation questions. Each sample has a question, a Wikipedia context paragraph and an answer span inside that context.

## Approach

* **Preprocessing:** question and context are tokenized together (`max_length = 384`). Long contexts are split into overlapping windows (`stride = 128`), and each answer's character position is mapped to start and end token positions using the offset mapping.
* **Model:** `AutoModelForQuestionAnswering` on `bert-base-uncased`, which predicts a start score and an end score for every token.
* **Training:** Hugging Face `Trainer`, 2 epochs, batch size 16, learning rate 3e-5, fp16 on a Colab T4 GPU (about 59 minutes).
* **Evaluation:** the best valid start/end pair is picked for each question and scored with Exact Match and F1 using the `squad` metric from `evaluate`.

## Project structure

```
squad-bert-qa/
├── notebooks/
│   └── squad_bert_qa.ipynb
├── requirements.txt
└── README.md
```
