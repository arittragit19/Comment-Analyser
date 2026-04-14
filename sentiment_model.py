import nltk
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import re
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data (if not already downloaded)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

class SentimentAnalyzer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
        self.svm_model = SVC(kernel='linear', random_state=42, probability=True)
        self.nb_model = MultinomialNB()
        self.lr_model = LogisticRegression(max_iter=1000, random_state=42)
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        text = str(text).lower()
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words and len(word) > 2]
        return ' '.join(words)
    
    def train_models(self, comments, labels):
        """Train all three models"""
        print("Preprocessing comments...")
        processed_comments = [self.preprocess_text(comment) for comment in comments]
        
        print("Vectorizing text...")
        X = self.vectorizer.fit_transform(processed_comments)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Train SVM
        print("Training SVM...")
        self.svm_model.fit(X_train, y_train)
        svm_pred = self.svm_model.predict(X_test)
        svm_acc = accuracy_score(y_test, svm_pred)
        
        # Train Naive Bayes
        print("Training Naive Bayes...")
        self.nb_model.fit(X_train, y_train)
        nb_pred = self.nb_model.predict(X_test)
        nb_acc = accuracy_score(y_test, nb_pred)
        
        # Train Logistic Regression
        print("Training Logistic Regression...")
        self.lr_model.fit(X_train, y_train)
        lr_pred = self.lr_model.predict(X_test)
        lr_acc = accuracy_score(y_test, lr_pred)
        
        print(f"\n{'='*50}")
        print(f"Model Accuracies on Test Set:")
        print(f"{'='*50}")
        print(f"SVM:                 {svm_acc:.3f} ({svm_acc*100:.1f}%)")
        print(f"Naive Bayes:         {nb_acc:.3f} ({nb_acc*100:.1f}%)")
        print(f"Logistic Regression: {lr_acc:.3f} ({lr_acc*100:.1f}%)")
        print(f"{'='*50}")
        
        return {
            'svm': svm_acc,
            'nb': nb_acc,
            'lr': lr_acc
        }
    
    def predict_sentiment(self, comments):
        """Predict sentiment for comments using all models"""
        processed_comments = [self.preprocess_text(comment) for comment in comments]
        X = self.vectorizer.transform(processed_comments)
        
        predictions = {
            'svm': self.svm_model.predict(X),
            'nb': self.nb_model.predict(X),
            'lr': self.lr_model.predict(X)
        }
        
        return predictions
    
    def get_sentiment_distribution(self, predictions):
        """Calculate percentage distribution of sentiments"""
        distribution = {}
        for model_name, preds in predictions.items():
            total = len(preds)
            positive = sum(1 for p in preds if p == 1)
            negative = sum(1 for p in preds if p == 0)
            neutral = total - positive - negative
            
            distribution[model_name] = {
                'positive': (positive / total) * 100,
                'negative': (negative / total) * 100,
                'neutral': (neutral / total) * 100
            }
        
        return distribution
    
    def get_best_model(self, accuracies):
        """Determine the most accurate model"""
        best_model = max(accuracies, key=accuracies.get)
        return best_model, accuracies[best_model]

def create_larger_dataset():
    """Create a more comprehensive dataset"""
    comments = [
        # Positive comments (40 samples)
        "Great video! Very informative and helpful",
        "I love this content, keep up the good work",
        "Amazing explanation, thank you so much",
        "This is fantastic, learned a lot today",
        "Best video on this topic ever",
        "Awesome work, really appreciate it",
        "Excellent presentation, very clear",
        "This helped me understand perfectly",
        "Wonderful content, subscribed",
        "Perfect tutorial, exactly what I needed",
        "Really good stuff, very well explained",
        "Outstanding video! Highly recommended",
        "Super helpful, thanks for sharing",
        "Brilliant content, love it",
        "This is gold! Very valuable information",
        "Exceptional quality content",
        "Very well made, professional presentation",
        "Incredibly useful, thank you",
        "Top notch explanation",
        "One of the best tutorials I've seen",
        "This is absolutely wonderful",
        "Perfect explanation, crystal clear",
        "Loved every minute of this",
        "Very insightful and well presented",
        "Simply the best explanation available",
        "This deserves more views",
        "So helpful, thank you for this",
        "Masterfully explained",
        "This is pure quality",
        "Highly valuable content",
        "Very impressed with this tutorial",
        "This is exactly what I needed",
        "Brilliantly explained",
        "Superb quality and content",
        "This saved me hours of confusion",
        "Fantastic work, very thorough",
        "This is top-tier content",
        "Exceptionally well done",
        "Very grateful for this video",
        "This deserves an award",
        
        # Negative comments (40 samples)
        "Terrible video, waste of time",
        "Worst explanation ever, very confusing",
        "I hate this content, completely useless",
        "This is garbage, don't waste your time",
        "Poor quality, very disappointing",
        "Bad advice, not helpful at all",
        "Waste of time, learned nothing",
        "Horrible presentation, couldn't follow",
        "This is misleading, incorrect information",
        "Very poor quality content",
        "Complete nonsense, don't bother",
        "Awful video, regret watching",
        "Terrible production quality",
        "Misleading and inaccurate",
        "Worst tutorial ever",
        "Useless content, zero value",
        "Very disappointing experience",
        "Poorly explained, very frustrating",
        "Not worth watching at all",
        "Absolute waste of time",
        "This is terrible, don't watch",
        "Very low quality and unhelpful",
        "This made things worse",
        "Completely wrong information",
        "Worst explanation I've seen",
        "This is a mess",
        "Very poor delivery",
        "This is useless garbage",
        "Terrible presentation skills",
        "This is misleading nonsense",
        "Very disappointed with this",
        "This was a complete waste",
        "Horrible quality content",
        "This is just bad",
        "Very unhelpful and confusing",
        "This makes no sense",
        "Poorly researched content",
        "This is a disaster",
        "Very frustrating experience",
        "This is pathetic",
        
        # Neutral comments (40 samples)
        "Okay video, could be better",
        "Not bad, not great either",
        "Average content, nothing special",
        "Decent explanation, but basic",
        "Fine video, I guess",
        "Middle of the road content",
        "Regular tutorial, standard stuff",
        "So-so quality, acceptable",
        "Moderate usefulness",
        "Fair presentation",
        "It's alright, nothing outstanding",
        "Decent enough I suppose",
        "Standard fare, nothing new",
        "Neither good nor bad",
        "Pretty average overall",
        "Just okay, nothing special",
        "Mediocre at best",
        "Somewhat helpful but limited",
        "Acceptable but not great",
        "Fairly standard content",
        "This is okay I guess",
        "Nothing special here",
        "Just regular content",
        "Not impressed but not angry",
        "Typical tutorial, nothing new",
        "This is fine, I suppose",
        "Average quality content",
        "Just standard stuff",
        "Not great, not terrible",
        "This is decent enough",
        "Fairly typical content",
        "Just another video",
        "Nothing to write home about",
        "This is passable",
        "Not outstanding but fine",
        "Just mediocre content",
        "This is satisfactory",
        "Decent but forgettable",
        "Just regular quality",
        "This is acceptable"
    ]
    
    labels = [1]*40 + [0]*40 + [2]*40
    return comments, labels

# Train and save models
def initialize_models():
    """Initialize and train sentiment models"""
    print("="*50)
    print("Initializing Sentiment Analyzer")
    print("="*50)
    
    analyzer = SentimentAnalyzer()
    
    # Create dataset
    print("\nCreating training dataset...")
    comments, labels = create_larger_dataset()
    print(f"Dataset size: {len(comments)} comments")
    print(f"Positive: {labels.count(1)}, Negative: {labels.count(0)}, Neutral: {labels.count(2)}")
    
    # Train models
    accuracies = analyzer.train_models(comments, labels)
    
    # Save models
    joblib.dump(analyzer, 'sentiment_analyzer.pkl')
    print("\n✅ Models saved to 'sentiment_analyzer.pkl'")
    
    return analyzer, accuracies

if __name__ == "__main__":
    initialize_models()