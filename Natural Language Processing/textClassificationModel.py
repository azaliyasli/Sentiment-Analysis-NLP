import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('Restaurant_Reviews.tsv', delimiter='\t', quoting=3) # 3 to ignore quotes

# Cleaning the Texts
nltk.download('stopwords')
corpus = []
for i in range(0, 1000):
    review = re.sub('[^a-zA-Z]', ' ', df['Review'][i])
    review = review.lower()
    review = review.split()
    ps = PorterStemmer()
    all_stopwords = stopwords.words('english')
    all_stopwords.remove('not')
    review = [ps.stem(word) for word in review if not word in set(all_stopwords)]
    review = ' '.join(review)
    corpus.append(review)
print(corpus)

# Creating Bag of Words Model
cv = CountVectorizer(max_features=500)
X = cv.fit_transform(corpus).toarray()
y = df.iloc[:,-1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Training Bayes Model
classifier1 = GaussianNB()
classifier1.fit(X_train, y_train)

# Training CART Model
classifier2 = DecisionTreeClassifier(criterion='gini',random_state=0)
classifier2.fit(X_train, y_train)

# Training C5.0 Model
classifier3 = DecisionTreeClassifier(criterion='entropy',random_state=0)
classifier3.fit(X_train, y_train)

# Training Maximum Entropy Model
classifier4 = LogisticRegression(max_iter=1000, random_state=0)
classifier4.fit(X_train, y_train)

# Predictions
y_pred_bayes = classifier1.predict(X_test)
y_pred_CART = classifier2.predict(X_test)
y_pred_c5 = classifier3.predict(X_test)
y_pred_maximumEntropy = classifier4.predict(X_test)

# Validation
acc1 = accuracy_score(y_test, y_pred_bayes)
acc2 = accuracy_score(y_test, y_pred_CART)
acc3 = accuracy_score(y_test, y_pred_c5)
acc4 = accuracy_score(y_test, y_pred_maximumEntropy)
print("Accuracy for Bayes: ", acc1)
print("Accuracy for CART: ", acc2)
print("Accuracy for C5.0: ", acc3)
print("Accuracy for Maximum Entropy: ", acc4)