<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img width="640" src="assets/banner-light.svg" alt="NLP Tutorial">
</picture>

Learn NLP by building it: classify text, match questions and translate sentences.<br>
Each tutorial explains one model and walks you from raw data to evaluation, in short, commented code.

<a href="#getting-started"><img height="26" src="https://img.shields.io/badge/Python_3.10-2B303B?style=flat-square&logo=python&logoColor=5B9DF5" alt="Python 3.10"></a>
<a href="https://pytorch.org"><img height="26" src="https://img.shields.io/badge/PyTorch_2.14-2B303B?style=flat-square&logo=pytorch&logoColor=FF6F4E" alt="PyTorch 2.14"></a>
<a href="LICENSE"><img height="26" src="https://img.shields.io/badge/MIT_License-2B303B?style=flat-square&logo=opensourceinitiative&logoColor=3DBB7E" alt="MIT License"></a>
<a href="https://github.com/lyeoni/nlp-tutorial/stargazers"><img height="26" src="https://img.shields.io/github/stars/lyeoni/nlp-tutorial?label=Stars&logo=github&logoColor=FFB52E&style=flat-square&labelColor=2B303B&color=2B303B" alt="GitHub stars"></a>

**[Tutorials](#tutorials)** &emsp; **[Getting started](#getting-started)** &emsp; **[Trained weights](#trained-weights)** &emsp; **[Contributing](#contributing)**

</div>

## Tutorials

### Text classification

| Tutorial | Model | Dataset | Result |
|:--|:--|:--|:--|
| **[News categories](news-category-classifcation)** | CBoW, LSTM, fastText | [HuffPost news](https://www.kaggle.com/rmisra/news-category-dataset) | 64.56% accuracy |
| **[Movie review sentiment](text-classification-transformer)** | [Transformer](https://arxiv.org/abs/1706.03762) encoder | IMDb reviews | 85.5% accuracy |
| **[Korean movie review sentiment](movie-rating-classification)** | [TextCNN](https://arxiv.org/abs/1408.5882) in Keras | Korean reviews | [See the notebook](movie-rating-classification/ipython_notebook/train.ipynb) |
| **[Question-answer matching](question-answer-matching)** | TF-IDF, CBoW, LSTM | Stack Exchange travel | [See similar questions](question-answer-matching#intrinsic-evaluation) |

### Machine translation

| Tutorial | Model | Dataset | Result |
|:--|:--|:--|:--|
| **[French to English with seq2seq](neural-machine-translation)** | LSTM with [attention](https://arxiv.org/abs/1508.04025), fastText | 135,842 sentence pairs | 55.31 BLEU |
| **[French to English with a Transformer](translation-transformer)** | [Transformer](https://arxiv.org/abs/1706.03762), SentencePiece | 135,842 sentence pairs | [See attention maps](translation-transformer#visualizing-multi-head-attention) |

Accuracy is measured on the validation set and BLEU on the test set, both from the original training runs.

For language modeling, see [pretraining-for-language-understanding](https://github.com/lyeoni/pretraining-for-language-understanding), which trains unidirectional and bidirectional models on Wikipedia.

## Getting started

Translate French to English with a trained model. The sentences are already in the repository, and the model is a 210MB download.

**1. Install.** Use Python 3.10. Each tutorial has its own `requirements.txt`, so give each one its own virtual environment.

```bash
git clone --depth 1 https://github.com/lyeoni/nlp-tutorial.git
cd nlp-tutorial
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r neural-machine-translation/requirements.txt
```

**2. Download the trained model.**

```bash
NMT=neural-machine-translation/nmt
python scripts/download_weights.py $NMT/{input,output}_emb_matrix.npy \
    $NMT/trained_model_parameters/{encoder,decoder}-n_layers2-hidden600-tf1-epochs10.pth
```

**3. Translate.**

```bash
cd $NMT
python evaluate.py \
    --encoder trained_model_parameters/encoder-n_layers2-hidden600-tf1-epochs10.pth \
    --decoder trained_model_parameters/decoder-n_layers2-hidden600-tf1-epochs10.pth
```

```text
Source:    j ai hate d avoir de tes nouvelles .
Answer:    i am looking forward to hearing from you soon .
Translate: i look forward to hearing from you .
```

It translates all 19,522 test sentences, then prints the BLEU score. This takes about 12 minutes on an Apple Silicon CPU, and Ctrl+C stops it earlier.

To train your own model, follow the README in each tutorial.

## Trained weights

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
