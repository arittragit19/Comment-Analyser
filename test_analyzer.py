import joblib
import sys
import os

# Add the current directory to path so Python can find the class
sys.path.append(os.path.dirname(__file__))

# Import the SentimentAnalyzer class from sentiment_model
from sentiment_model import SentimentAnalyzer

def test_analyzer():
    # Check if model file exists
    if not os.path.exists('sentiment_analyzer.pkl'):
        print("❌ Model file not found!")
        print("\nPlease train the model first by running:")
        print("   python sentiment_model.py")
        return
    
    try:
        # Load the trained model
        print("📂 Loading trained model...")
        analyzer = joblib.load('sentiment_analyzer.pkl')
        print("✅ Model loaded successfully!\n")
        
        # Test comments
        test_comments = [
            "This is an amazing video, I love it!",
            "Terrible content, waste of time",
            "It's okay, nothing special",
            "Excellent work! Very helpful",
            "This is confusing and badly explained"
        ]
        
        print("="*60)
        print("SENTIMENT ANALYSIS TEST")
        print("="*60)
        
        # Predict sentiments
        predictions = analyzer.predict_sentiment(test_comments)
        
        # Display results
        for i, comment in enumerate(test_comments, 1):
            print(f"\n📝 Comment {i}: {comment}")
            print("-" * 40)
            
            for model in ['svm', 'nb', 'lr']:
                sentiment = predictions[model][i-1]
                sentiment_text = {1: "Positive 😊", 0: "Negative 😞", 2: "Neutral 😐"}[sentiment]
                model_display = {'svm': 'SVM', 'nb': 'Naive Bayes', 'lr': 'Logistic Regression'}[model]
                print(f"  {model_display:18} → {sentiment_text}")
        
        # Get distribution
        distribution = analyzer.get_sentiment_distribution(predictions)
        
        print("\n" + "="*60)
        print("OVERALL DISTRIBUTION (SVM Model)")
        print("="*60)
        svm_dist = distribution['svm']
        print(f"  Positive Comments: {svm_dist['positive']:.1f}%")
        print(f"  Negative Comments: {svm_dist['negative']:.1f}%")
        print(f"  Neutral Comments:  {svm_dist['neutral']:.1f}%")
        
        print("\n✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_analyzer()