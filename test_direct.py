import joblib
import sys

# Try to load the trained model
try:
    # Load the entire analyzer object
    analyzer = joblib.load('sentiment_analyzer.pkl')
    print("✅ Model loaded successfully!")
    
    # Test comments
    test_comments = [
        "This is an amazing video, I love it!",
        "Terrible content, waste of time",
        "It's okay, nothing special"
    ]
    
    # Predict sentiments
    predictions = analyzer.predict_sentiment(test_comments)
    distribution = analyzer.get_sentiment_distribution(predictions)
    
    print("\nTest Results:")
    print("-" * 40)
    for i, comment in enumerate(test_comments):
        print(f"\nComment {i+1}: {comment}")
        for model in ['svm', 'nb', 'lr']:
            sentiment = predictions[model][i]
            sentiment_text = {1: "Positive 😊", 0: "Negative 😞", 2: "Neutral 😐"}[sentiment]
            print(f"  {model.upper()}: {sentiment_text}")
    
    # Show distribution
    print("\n" + "="*50)
    print("Overall Sentiment Distribution (using SVM):")
    print("="*50)
    svm_dist = distribution['svm']
    print(f"Positive: {svm_dist['positive']:.1f}%")
    print(f"Negative: {svm_dist['negative']:.1f}%")
    print(f"Neutral: {svm_dist['neutral']:.1f}%")
    
    print("\n✅ Test completed successfully!")
    
except FileNotFoundError:
    print("❌ Model file 'sentiment_analyzer.pkl' not found.")
    print("Please run 'python sentiment_model.py' first to train the models.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\n💡 Tip: Make sure you've trained the model first by running:")
    print("   python sentiment_model.py")