# 🍽️ Restaurant Review Sentiment Analysis

## 📌 Overview
This project applies Natural Language Processing (NLP) techniques to classify restaurant reviews as positive or negative.  
It demonstrates text preprocessing, Bag-of-Words feature extraction, and multiple machine learning classification models.

## ✨ Features
- Text preprocessing (cleaning, tokenization, stemming, stopword removal)
- Bag-of-Words model with `CountVectorizer`
- Trained and compared multiple classifiers:
  - Naive Bayes
  - CART (Decision Tree - Gini Index)
  - C5.0 (Decision Tree - Entropy)
  - Maximum Entropy (Logistic Regression)
- Model evaluation using accuracy scores

## 📂 Dataset
- **Restaurant_Reviews.tsv**  
  Contains 1000 restaurant reviews with binary sentiment labels (0 = Negative, 1 = Positive).

## 🛠 Requirements
- Python 3.x
- pandas
- numpy
- nltk
- scikit-learn
