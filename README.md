# NLP Tutorial

[![License](https://img.shields.io/github/license/lyeoni/nlp-tutorial?style=flat-square)](LICENSE)
[![GitHub issues](https://img.shields.io/github/issues/lyeoni/nlp-tutorial?style=flat-square)](https://github.com/lyeoni/nlp-tutorial/issues)
[![GitHub stars](https://img.shields.io/github/stars/lyeoni/nlp-tutorial?style=flat-square&color=important)](https://github.com/lyeoni/nlp-tutorial/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/lyeoni/nlp-tutorial?style=flat-square&color=blueviolet)](https://github.com/lyeoni/nlp-tutorial/network/members)

Step-by-step NLP (Natural Language Processing) tutorials for simple real-world tasks, built on [PyTorch](https://pytorch.org).
Each tutorial explains the model, then walks through preprocessing, training and evaluation with short, commented code.

<p align="center">
<img width="600" src="translation-transformer/images/attention_visualize2.png" alt="Attention heads of the translation Transformer">
<br>
<em>Translating "Je ferai n'importe quoi pour lui." The decoder looks at "n'importe" when it writes "anything".</em>
</p>

## Contents

- [Tutorials](#tutorials)
- [Getting Started](#getting-started)
- [Trained Weights](#trained-weights)
- [Contributing](#contributing)
- [License](#license)

## Tutorials

### Text Classification

| Tutorial | Model | Dataset | Result |
|---|---|---|---|
| [News Category Classification](news-category-classifcation) | CBoW, LSTM, fastText | [HuffPost news](https://www.kaggle.com/rmisra/news-category-dataset) | 64.56% validation accuracy |
| [IMDb Movie Review Classification](text-classification-transformer) | [Transformer](https://arxiv.org/abs/1706.03762) encoder | IMDb movie reviews | 85.5% validation accuracy |
| [Question-Answer Matching](question-answer-matching) | TF-IDF, CBoW, LSTM | Stack Exchange (travel) | [Similar questions](question-answer-matching#intrinsic-evaluation) |
| [Movie Review Classification (Korean)](movie-rating-classification) | [TextCNN](https://arxiv.org/abs/1408.5882) (Keras) | Korean movie reviews | [Notebook](movie-rating-classification/ipython_notebook/train.ipynb) |

### Machine Translation

| Tutorial | Model | Dataset | Result |
|---|---|---|---|
| [French to English - seq2seq](neural-machine-translation) | LSTM with [attention](https://arxiv.org/abs/1508.04025), fastText | French-English sentence pairs | 55.31 BLEU |
| [French to English - Transformer](translation-transformer) | [Transformer](https://arxiv.org/abs/1706.03762), SentencePiece | French-English sentence pairs | [Attention maps](translation-transformer#visualizing-multi-head-attention) |

The results come from the original training runs. The tutorial pages show the settings.

### Language Modeling

[Pretraining for Language Understanding](https://github.com/lyeoni/pretraining-for-language-understanding) is a separate repository. It trains unidirectional and bidirectional language models on Wikipedia.

## Getting Started

The tutorials were tested with Python 3.10. Each one has its own `requirements.txt`, so use a separate virtual environment for each tutorial.

This example translates French to English with a trained model. The dataset is already in the repository, and the download is about 210MB.

```bash
git clone --depth 1 https://github.com/lyeoni/nlp-tutorial.git
cd nlp-tutorial

python3.10 -m venv .venv
source .venv/bin/activate
pip install -r neural-machine-translation/requirements.txt

W=neural-machine-translation/nmt
python scripts/download_weights.py $W/input_emb_matrix.npy $W/output_emb_matrix.npy \
    $W/trained_model_parameters/encoder-n_layers2-hidden600-tf1-epochs10.pth \
    $W/trained_model_parameters/decoder-n_layers2-hidden600-tf1-epochs10.pth

cd $W
python evaluate.py \
    --encoder trained_model_parameters/encoder-n_layers2-hidden600-tf1-epochs10.pth \
    --decoder trained_model_parameters/decoder-n_layers2-hidden600-tf1-epochs10.pth
```

```
Source:	j ai hate d avoir de tes nouvelles .
Answer:	i am looking forward to hearing from you soon .
Translate: i look forward to hearing from you .
```

The script translates all 19,522 test sentences and prints the BLEU score at the end. This takes about 12 minutes on an Apple Silicon CPU. Press Ctrl+C to stop earlier.

To train a model yourself, follow the README of the tutorial.

## Trained Weights

Trained weights and word vectors are not stored on `master`. The script downloads them from the [v1.0.0](https://github.com/lyeoni/nlp-tutorial/releases/tag/v1.0.0) tag, checks them, and saves them where the tutorials expect them.

```bash
python scripts/download_weights.py --list                          # show all files
python scripts/download_weights.py neural-machine-translation/nmt  # one directory
python scripts/download_weights.py                                 # everything (1.3GB)
```

<details>
<summary>If you cloned this repository before the weights were moved</summary>

- `git pull` removes the old copies of these files. Run the script to get them back.
- If `git pull` stops because you changed one of the files, back up your file first.
- Git ignores these files, so checking out `v1.0.0` can overwrite weights that you trained at the same paths. Back them up first.

</details>

## Contributing

Questions, bug reports and fixes are welcome. Please open an [issue](https://github.com/lyeoni/nlp-tutorial/issues) or a pull request. For a bug, include your Python and library versions and the full error message.

## License

This project is released under the [MIT License](LICENSE).
