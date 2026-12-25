<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img width="640" src="assets/banner-light.svg" alt="NLP Tutorial">
</picture>

Learn NLP by building it: classify text, match questions and translate sentences.<br>
Each tutorial explains one model and walks you from raw data to evaluation, in short, commented code.

<a href="#getting-started"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/tag-python-dark.svg"><img height="34" src="assets/tag-python-light.svg" alt="Python 3.10"></picture></a>
<a href="https://pytorch.org"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/tag-pytorch-dark.svg"><img height="34" src="assets/tag-pytorch-light.svg" alt="PyTorch 2.14"></picture></a>
<a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/tag-license-dark.svg"><img height="34" src="assets/tag-license-light.svg" alt="MIT license"></picture></a>

</div>

## Tutorials

<table>
<tr>
<td width="50%" valign="top">
<a href="news-category-classifcation"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/news-dark.svg"><img width="100%" src="assets/news-light.svg" alt="Example: a headline is labeled as science"></picture></a>
<h3><a href="news-category-classifcation">News categories</a></h3>
<p>Sort HuffPost articles into 41 categories. Compares CBoW and LSTM, with and without fastText vectors.</p>
<p><b>64.56%</b> validation accuracy</p>
</td>
<td width="50%" valign="top">
<a href="text-classification-transformer"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/imdb-dark.svg"><img width="100%" src="assets/imdb-light.svg" alt="Example: a review is labeled as negative"></picture></a>
<h3><a href="text-classification-transformer">Movie review sentiment</a></h3>
<p>Tell positive IMDb reviews from negative ones with a <a href="https://arxiv.org/abs/1706.03762">Transformer</a> encoder.</p>
<p><b>85.5%</b> validation accuracy</p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="movie-rating-classification"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/korean-dark.svg"><img width="100%" src="assets/korean-light.svg" alt="Example: a Korean review is labeled as positive"></picture></a>
<h3><a href="movie-rating-classification">Korean movie review sentiment</a></h3>
<p>Do the same for Korean reviews with <a href="https://arxiv.org/abs/1408.5882">TextCNN</a>. This one uses Keras.</p>
<p><a href="movie-rating-classification/ipython_notebook/train.ipynb">Training notebook</a></p>
</td>
<td width="50%" valign="top">
<a href="question-answer-matching"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/matching-dark.svg"><img width="100%" src="assets/matching-light.svg" alt="Example: two similar questions about an expired passport"></picture></a>
<h3><a href="question-answer-matching">Question matching</a></h3>
<p>Find similar travel questions on Stack Exchange with an LSTM and CBoW, and use their answers.</p>
<p><a href="question-answer-matching#intrinsic-evaluation">Example matches</a></p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="neural-machine-translation"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/seq2seq-dark.svg"><img width="100%" src="assets/seq2seq-light.svg" alt="Example: a French sentence becomes an English one"></picture></a>
<h3><a href="neural-machine-translation">Translation with seq2seq</a></h3>
<p>Translate French to English with an LSTM encoder and decoder, <a href="https://arxiv.org/abs/1508.04025">attention</a> and fastText vectors.</p>
<p><b>55.31</b> BLEU on the test set</p>
</td>
<td width="50%" valign="top">
<a href="translation-transformer"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/transformer-dark.svg"><img width="100%" src="assets/transformer-light.svg" alt="Example: a French sentence becomes an English one"></picture></a>
<h3><a href="translation-transformer">Translation with Transformer</a></h3>
<p>Translate the same sentences with a full <a href="https://arxiv.org/abs/1706.03762">Transformer</a> and SentencePiece tokens.</p>
<p><a href="translation-transformer#visualizing-multi-head-attention">Attention maps</a></p>
</td>
</tr>
</table>

The scores come from the original training runs, and the drawings are simplified examples. For language models, see [pretraining-for-language-understanding](https://github.com/lyeoni/pretraining-for-language-understanding).

## Getting started

Pick a tutorial above and follow its README to train a model yourself. Or try a trained one first: these steps translate French to English.

**1. Install.** Use Python 3.10 and a separate virtual environment for each tutorial.

```bash
git clone --depth 1 https://github.com/lyeoni/nlp-tutorial.git
cd nlp-tutorial
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r neural-machine-translation/requirements.txt
```

**2. Download the trained model** (210MB).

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

<details>
<summary>Download other trained models</summary>
<br>

The seq2seq translation and question matching tutorials have trained models, and the news tutorial has word vectors. Run the script from the repository root. It saves each file where the tutorial expects it.

```bash
python scripts/download_weights.py --list                    # show all files
python scripts/download_weights.py question-answer-matching  # one tutorial
python scripts/download_weights.py                           # everything (1.3GB)
```

</details>

<details>
<summary>Update a clone from before December 2026</summary>
<br>

Trained models used to be stored on `master`. They are now downloaded from the [v1.0.0](https://github.com/lyeoni/nlp-tutorial/releases/tag/v1.0.0) tag.

- `git pull` removes the old copies. Run the script above to get them back.
- If `git pull` stops because you changed one of the files, back up your file first.
- Git ignores these files, so checking out `v1.0.0` can overwrite models that you trained at the same paths. Back them up first.

</details>

## Contributing

Questions, bug reports and fixes are welcome in [issues](https://github.com/lyeoni/nlp-tutorial/issues) and pull requests. For a bug, include your Python and library versions and the full error message.

Released under the [MIT License](LICENSE).
