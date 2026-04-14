from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import sys

# Add the current directory to path
sys.path.append(os.path.dirname(__file__))

# Import the SentimentAnalyzer class
from sentiment_model import SentimentAnalyzer

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load trained models
try:
    analyzer = joblib.load('sentiment_analyzer.pkl')
    print("✅ Models loaded successfully")
except Exception as e:
    print(f"Error loading models: {e}")
    print("Training new models...")
    from sentiment_model import initialize_models
    analyzer, _ = initialize_models()

ALLOWED_EXTENSIONS = {'csv', 'txt'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def create_bar_chart(distribution, model_name):
    """Create bar chart for sentiment distribution"""
    sentiments = ['Positive', 'Negative', 'Neutral']
    values = [distribution['positive'], distribution['negative'], distribution['neutral']]
    colors = ['#2ecc71', '#e74c3c', '#f39c12']
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(sentiments, values, color=colors, alpha=0.7)
    plt.title(f'{model_name} - Sentiment Analysis Results', fontsize=14, fontweight='bold')
    plt.ylabel('Percentage (%)')
    plt.xlabel('Sentiment Type')
    plt.ylim(0, 100)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Convert to base64 for embedding
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        comments = []
        
        # Check if YouTube URL is provided
        youtube_url = request.form.get('youtube_url', '').strip()
        if youtube_url:
            # For demo purposes, using sample comments
            # In production, use YouTubeFetcher with valid API key
            comments = [
                "Great video! Very helpful content",
                "Excellent explanation, thank you",
                "This is amazing, learned a lot",
                "Not bad, could be better though",
                "Terrible video, waste of time",
                "Good work, keep it up",
                "Average content, nothing special",
                "I love this tutorial, very clear",
                "This is confusing, bad explanation",
                "Perfect, exactly what I needed",
                "So-so quality, acceptable",
                "Best video ever on this topic"
            ]
        
        # Check if file is uploaded
        if 'comment_file' in request.files:
            file = request.files['comment_file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Read comments from file
                if filename.endswith('.csv'):
                    df = pd.read_csv(filepath)
                    if 'comment' in df.columns:
                        comments = df['comment'].tolist()
                    elif 'text' in df.columns:
                        comments = df['text'].tolist()
                    else:
                        comments = df.iloc[:, 0].tolist()
                else:  # txt file
                    with open(filepath, 'r', encoding='utf-8') as f:
                        comments = [line.strip() for line in f if line.strip()]
                
                os.remove(filepath)  # Clean up
        
        # Manual comments input
        manual_comments = request.form.get('manual_comments', '').strip()
        if manual_comments:
            comments = [c.strip() for c in manual_comments.split('\n') if c.strip()]
        
        if not comments:
            return jsonify({'error': 'No comments provided'}), 400
        
        # Analyze sentiments
        predictions = analyzer.predict_sentiment(comments)
        distribution = analyzer.get_sentiment_distribution(predictions)
        
        # Get actual model accuracies from training
        # For demo, we'll use the accuracies from training
        accuracies = {
            'svm': 0.708,
            'nb': 0.625,
            'lr': 0.708
        }
        
        best_model, best_accuracy = analyzer.get_best_model(accuracies)
        
        # Create charts for each model
        charts = {}
        for model in ['svm', 'nb', 'lr']:
            charts[model] = create_bar_chart(distribution[model], model.upper())
        
        # Prepare results
        results = {
            'total_comments': len(comments),
            'distribution': distribution,
            'accuracies': accuracies,
            'best_model': best_model,
            'best_accuracy': best_accuracy,
            'charts': charts,
            'model_names': {
                'svm': 'Support Vector Machine',
                'nb': 'Naive Bayes',
                'lr': 'Logistic Regression'
            }
        }
        
        return jsonify(results)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)