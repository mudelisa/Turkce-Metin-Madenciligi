# Sentiment Analysis and Review Generation for Turkish E-Commerce Reviews

A Python project that analyzes Turkish product reviews, predicts their sentiment and generates new review text. I built it together with a classmate for our text mining course.

## What it does

- **Word analysis:** Most frequent words in positive and negative reviews, TF-IDF scores, bigrams and word clouds
- **Sentiment analysis:** Comparison of Logistic Regression and Naive Bayes with TF-IDF, plus a bidirectional LSTM model
- **Negation handling:** Phrases such as "güzel değil" (not nice) are merged into a single token, `notgüzel`, so the model treats the negation as a separate word
- **Text generation:** Generates positive or negative reviews with a character-level GRU model

## Review panel

A panel built with PyQt5 and Selenium. It generates review text based on the product category and star rating. The interface is in Turkish.

![Review panel](docs/yorum-paneli.png)

## Word clouds

| Positive reviews | Negative reviews |
|---|---|
| ![Positive reviews](docs/kelime-bulutu-pozitif.png) | ![Negative reviews](docs/kelime-bulutu-negatif.png) |

| Frequent words in positive reviews | Frequent words in negative reviews |
|---|---|
| ![Word frequencies in positive reviews](docs/kelime-frekans-pozitif.png) | ![Word frequencies in negative reviews](docs/kelime-frekans-negatif.png) |

## Results

The dataset has 19,023 reviews: 13,729 positive and 5,294 negative. 20% of the data was kept for testing.

| Model | Accuracy | Recall (negative reviews) | Recall (positive reviews) |
|---|---|---|---|
| Logistic Regression | 92.56% | 92% | 93% |
| Naive Bayes | 90.59% | 67% | 99% |
| Bidirectional LSTM | 92.83% (validation) | - | - |

Naive Bayes has the highest recall on positive reviews. Logistic Regression gives balanced results on both classes.

## Files

| File | Purpose |
|---|---|
| `ai/preprocessing.py` | Cleaning, stop words and negation handling |
| `ai/text_mining.py` | Word analysis and charts |
| `ai/sentiment_analysis.py` | Logistic Regression and Naive Bayes |
| `ai/sentiment_ltsm.py`, `ai/predict_ltsm.py` | LSTM training and prediction |
| `ai/train_pozitif.py`, `ai/train_negatif.py` | Training of the text generation models |
| `ai/TFmodel.py`, `ai/prediction.py` | GRU model and review generation |

## Running the project

Built with Python 3.10.

1. Install the libraries and the Turkish stop word list:

   ```bash
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('stopwords')"
   ```

2. Put a dataset with the columns `Index`, `Yorum` (review) and `Duygu` (sentiment: 1 positive, 0 negative) in the main folder as `dataset.csv`. The dataset is not included in this repository.
3. Run the commands from the main folder:

   ```bash
   python ai/text_mining.py
   python ai/sentiment_analysis.py
   python ai/sentiment_ltsm.py
   ```

To generate reviews, run `train_pozitif.py` and `train_negatif.py` first, then `prediction.py`. The trained models are not included because of their size.
