<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img width="640" src="assets/banner-light.svg" alt="NLP Tutorial">
</picture>

Learn NLP by building it: classify text, match questions and translate sentences.<br>
Each tutorial explains one model and walks you from raw data to evaluation, in short, commented code.

<a href="#getting-started"><img height="34" src="assets/tag-python.svg" alt="Python 3.10"></a>
<a href="https://pytorch.org"><img height="34" src="assets/tag-pytorch.svg" alt="PyTorch 2.14"></a>
<a href="LICENSE"><img height="34" src="assets/tag-license.svg" alt="MIT license"></a>

</div>

## Tutorials

The tutorials go from simpler to more complex models, but each one works on its own.

<table>
<tr>
<td width="50%" valign="top">
<a href="1-news-category-classification"><img width="100%" src="assets/news.svg" alt="Example: a headline is labeled as science"></a>
<h3><a href="1-news-category-classification">1. News categories</a></h3>
<p>Sort HuffPost articles into 41 categories. Compares CBoW and LSTM, with and without fastText vectors.</p>
<p><b>64.56%</b> validation accuracy</p>
</td>
<td width="50%" valign="top">
<a href="2-korean-sentiment-analysis"><img width="100%" src="assets/korean.svg" alt="Example: a Korean review is labeled as positive"></a>
<h3><a href="2-korean-sentiment-analysis">2. Korean sentiment analysis</a></h3>
<p>Tell positive Korean movie reviews from negative ones with <a href="https://arxiv.org/abs/1408.5882">TextCNN</a>. This one uses Keras.</p>
<p><a href="2-korean-sentiment-analysis/ipython_notebook/train.ipynb">Training notebook</a></p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="3-question-answer-matching"><img width="100%" src="assets/matching.svg" alt="Example: two similar questions about an expired passport"></a>
<h3><a href="3-question-answer-matching">3. Question matching</a></h3>
<p>Find similar travel questions on Stack Exchange with an LSTM and CBoW, and use their answers.</p>
<p><a href="3-question-answer-matching#intrinsic-evaluation">Example matches</a></p>
</td>
<td width="50%" valign="top">
<a href="4-neural-machine-translation"><img width="100%" src="assets/seq2seq.svg" alt="Example: a French sentence becomes an English one"></a>
<h3><a href="4-neural-machine-translation">4. Translation with seq2seq</a></h3>
<p>Translate French to English with an LSTM encoder and decoder, <a href="https://arxiv.org/abs/1508.04025">attention</a> and fastText vectors.</p>
<p><b>55.31</b> BLEU on the test set</p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="5-sentiment-analysis-transformer"><img width="100%" src="assets/imdb.svg" alt="Example: a review is labeled as negative"></a>
<h3><a href="5-sentiment-analysis-transformer">5. Sentiment analysis with Transformer</a></h3>
<p>Tell positive IMDb reviews from negative ones with a <a href="https://arxiv.org/abs/1706.03762">Transformer</a> encoder.</p>
<p><b>85.5%</b> validation accuracy</p>
</td>
<td width="50%" valign="top">
<a href="6-translation-transformer"><img width="100%" src="assets/transformer.svg" alt="Example: a French sentence becomes an English one"></a>
<h3><a href="6-translation-transformer">6. Translation with Transformer</a></h3>
<p>Translate French to English again, now with a full <a href="https://arxiv.org/abs/1706.03762">Transformer</a> and SentencePiece tokens.</p>
<p><a href="6-translation-transformer#visualizing-multi-head-attention">Attention maps</a></p>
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
pip install -r 4-neural-machine-translation/requirements.txt
```

**2. Download the trained model** (210MB).

```bash
NMT=4-neural-machine-translation/nmt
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
python scripts/download_weights.py --list                      # show all files
python scripts/download_weights.py 3-question-answer-matching  # one tutorial
python scripts/download_weights.py                             # everything (1.3GB)
```

</details>

<details>
<summary>Update a clone from before December 2026</summary>
<br>

Trained models used to be stored on `master`. They are now downloaded from the [v1.0.0](https://github.com/lyeoni/nlp-tutorial/releases/tag/v1.0.0) tag.

- `git pull` removes the old copies. Run the script above to get them back.
- If `git pull` stops because you changed one of the files, back up your file first.
- The tutorial folders now start with a number, such as `4-neural-machine-translation`. Models that you trained stay in the old folder, so move them yourself.
- Git ignores these files, so checking out `v1.0.0` can overwrite models that you trained at the same paths. Back them up first.

</details>

## Contributing

Questions, bug reports and fixes are welcome in [issues](https://github.com/lyeoni/nlp-tutorial/issues) and pull requests. For a bug, include your Python and library versions and the full error message.

Released under the [MIT License](LICENSE).
