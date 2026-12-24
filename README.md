# NLP Tutorial
[![LICENSE](https://img.shields.io/github/license/lyeoni/nlp-tutorial?style=flat-square)](https://github.com/lyeoni/nlp-tutorial/blob/master/LICENSE)
[![GitHub issues](https://img.shields.io/github/issues/lyeoni/nlp-tutorial?style=flat-square)](https://github.com/lyeoni/nlp-tutorial/issues)
[![GitHub stars](https://img.shields.io/github/stars/lyeoni/nlp-tutorial?style=flat-square&color=important)](https://github.com/lyeoni/nlp-tutorial/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/lyeoni/nlp-tutorial?style=flat-square&color=blueviolet)](https://github.com/lyeoni/nlp-tutorial/network/members)

A list of NLP(Natural Language Processing) tutorials built on PyTorch.
<br><br>
<p align="center">
<img width="350" src="https://raw.githubusercontent.com/pytorch/pytorch/master/docs/source/_static/img/pytorch-logo-dark.png"  align="middle">
</p>

## Table of Contents
A step-by-step tutorial on how to implement and adapt to the simple real-word NLP task.

Trained weights and word vectors are not stored on `master`. Download them from the [v1.0.0](https://github.com/lyeoni/nlp-tutorial/releases/tag/v1.0.0) tag when you need them:
```
$ git clone --depth 1 https://github.com/lyeoni/nlp-tutorial.git
$ cd nlp-tutorial
$ python download_weights.py --list
$ python download_weights.py neural-machine-translation/nmt
```
If you cloned this repository before, `git pull` removes the old copies of these files. Run the script to get them back. If `git pull` stops because you changed one of them, back up your file first.

Git ignores these files, so checking out `v1.0.0` can overwrite weights that you trained at the same paths. Back them up first.


### Text Classification

#### [News Category Classification](https://github.com/lyeoni/nlp-tutorial/tree/master/news-category-classifcation)
This repo provides a simple PyTorch implementation of Text Classification, with simple annotation. Here we use _Huffpost_ news corpus including corresponding category. The classification model trained on this dataset identify the category of news article based on their headlines and descriptions.
<br>**_Keyword_:** _CBoW, LSTM, fastText, Text cateogrization_<br>

#### [IMDb Movie Review Classification](https://github.com/lyeoni/nlp-tutorial/tree/master/text-classification-transformer)
This text classification tutorial trains a transformer model on the IMDb movie review dataset for sentiment analysis. It provides a simple PyTorch implementation, with simple annotation.
<br>**_Keyword_:** _Transformer, Sentiment analysis_<br>

#### [Question-Answer Matching](https://github.com/lyeoni/nlp-tutorial/tree/master/question-answer-matching)
This repo provides a simple PyTorch implementation of Question-Answer matching. Here we use the corpus from _Stack Exchange_ to build embeddings for entire questions. Using those embeddings, we find similar questions for a given question, and show the corresponding answers to those I found.
<br>**_Keyword_:** _CBoW, TF-IDF, LSTM with variable-length seqeucnes_<br>

#### [Movie Review Classification (Korean NLP)](https://github.com/lyeoni/nlp-tutorial/tree/master/movie-rating-classification)
This repo provides a simple Keras implementation of TextCNN for Text Classification. Here we use the _movie review_ corpus written in Korean. The model trained on this dataset identify the sentiment based on review text.
<br>**_Keyword_:** _TextCNN, Sentiment analysis_<br>

<br>

### Neural Machine Translation
#### [English to French Translation - seq2seq](https://github.com/lyeoni/nlp-tutorial/tree/master/neural-machine-translation)
This neural machine translation tutorial trains a seq2seq model on a set of many thousands of English to French translation pairs to translate from English to French. It provides an intrinsic/extrinsic comparison of various sequence-to-sequence (seq2seq) models in translation.
<br>**_Keyword_:** _sequence to seqeunce network(seq2seq), Attention, Autoregressive, Teacher-forcing_<br>

#### [French to English Translation - Transformer](https://github.com/lyeoni/nlp-tutorial/tree/master/translation-transformer)
This neural machine translation tutorial trains a Transformer model on a set of many thousands of French to English translation pairs to translate from French to English. It provides a simple PyTorch implementation, with simple annotation.
<br>**_Keyword_:** _Transformer, SentencePiece_<br>

<br>

### Natural Language Understanding
#### [Neural Language Model](https://github.com/lyeoni/pretraining-for-language-understanding)
This repo provides a simple PyTorch implementation of Neural Language Model for natural language understanding. Here we implement unidirectional/bidirectional language models, and pre-train language representations from unlabeled text (_Wikipedia_ corpus).
<br>**_Keyword_:** _Autoregressive language model, Perplexity_<br>