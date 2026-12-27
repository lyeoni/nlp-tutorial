import argparse
import pickle
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from nltk.tokenize.moses import MosesTokenizer

def argparser():
    p = argparse.ArgumentParser()

    p.add_argument('-model',
                   required=True,
                   help='model file saved by train.py')

    p.add_argument('-tokenizer',
                   required=True,
                   help='tokenizer file saved by train.py. Load only files that you trust')

    p.add_argument('-text',
                   required=True,
                   help='text to classify')

    config = p.parse_args()

    return config

if __name__ == "__main__":
    config = argparser()

    model = load_model(config.model)
    with open(config.tokenizer, 'rb') as f:
        tokenizer, category_dict = pickle.load(f)

    # The text must be tokenized in the same way as the training corpus (tokenization_en.py)
    tokens = MosesTokenizer().tokenize(config.text.strip(), escape=False)
    x = pad_sequences(tokenizer.texts_to_sequences([tokens]), model.input_shape[1])
    pred = model.predict(x, verbose=0)[0]

    # top-3 categories
    for i in pred.argsort()[::-1][:3]:
        print('{}\t{:.4f}'.format(category_dict[i], pred[i]))
