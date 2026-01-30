# ml-service/scripts/ml_service.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK data
print("📥 Downloading NLTK data...")
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

print("✅ NLTK data ready\n")


class IssueClassifier:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]
        return ' '.join(words)
    
    def load(self, base_dir):
        """Load trained model"""
        base_path = Path(base_dir)
        
        try:
            self.model = joblib.load(base_path / 'model.pkl')
            self.vectorizer = joblib.load(base_path / 'vectorizer.pkl')
            self.label_encoder = joblib.load(base_path / 'encoder.pkl')
            print(f"✅ Category classifier loaded from {base_path}")
        except Exception as e:
            print(f"❌ Error loading category classifier: {e}")
            raise
    
    def predict(self, text):
        """Predict category"""
        if not self.model:
            raise ValueError("Model not loaded!")
        
        text_processed = self.preprocess_text(text)
        text_vector = self.vectorizer.transform([text_processed])
        
        prediction_encoded = self.model.predict(text_vector)[0]
        prediction_proba = self.model.predict_proba(text_vector)[0]
        
        category = self.label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(max(prediction_proba))
        
        top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
        top_3_categories = self.label_encoder.inverse_transform(top_3_indices)
        top_3_probabilities = prediction_proba[top_3_indices]
        
        return {
            'category': category,
            'confidence': confidence,
            'top_3': list(zip(top_3_categories.tolist(), top_3_probabilities.tolist()))
        }


class PriorityPredictor:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]
        return ' '.join(words)
    
    def load(self, base_dir):
        """Load trained model"""
        base_path = Path(base_dir)
        
        try:
            self.model = joblib.load(base_path / 'model.pkl')
            self.vectorizer = joblib.load(base_path / 'vectorizer.pkl')
            self.label_encoder = joblib.load(base_path / 'encoder.pkl')
            print(f"✅ Priority predictor loaded from {base_path}")
        except Exception as e:
            print(f"❌ Error loading priority predictor: {e}")
            raise
    
    def predict(self, text):
        """Predict priority"""
        if not self.model:
            raise ValueError("Model not loaded!")
        
        text_processed = self.preprocess_text(text)
        text_vector = self.vectorizer.transform([text_processed])
        
        prediction_encoded = self.model.predict(text_vector)[0]
        prediction_proba = self.model.predict_proba(text_vector)[0]
        
        priority = self.label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(max(prediction_proba))
        
        return {
            'priority': priority,
            'confidence': confidence
        }


# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Get models directory
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'

# Load models
print("🔄 Loading models...")

try:
    category_classifier = IssueClassifier()
    category_classifier.load(MODELS_DIR / 'category_classifier')
    
    priority_predictor = PriorityPredictor()
    priority_predictor.load(MODELS_DIR / 'priority_predictor')
    
    print("\n✅ All models loaded successfully!\n")
except Exception as e:
    print(f"\n❌ Error loading models: {e}")
    print("\nMake sure you've trained the models first:")
    print("1. python scripts/train_category_classifier.py")
    print("2. python scripts/train_priority_predictor.py\n")
    exit(1)


# ============= API ENDPOINTS =============

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'ML Prediction Service',
        'version': '1.0.0',
        'models': {
            'category_classifier': 'loaded',
            'priority_predictor': 'loaded'
        }
    })


@app.route('/predict/category', methods=['POST'])
def predict_category():
    """Predict issue category"""
    try:
        data = request.json
        
        if not data or 'description' not in data:
            return jsonify({
                'success': False,
                'error': 'Description is required'
            }), 400
        
        description = data['description']
        
        if not description or not description.strip():
            return jsonify({
                'success': False,
                'error': 'Description cannot be empty'
            }), 400
        
        result = category_classifier.predict(description)
        
        return jsonify({
            'success': True,
            'data': {
                'category': result['category'],
                'confidence': round(result['confidence'], 3),
                'top_3': [(cat, round(float(prob), 3)) for cat, prob in result['top_3']]
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/predict/priority', methods=['POST'])
def predict_priority():
    """Predict issue priority"""
    try:
        data = request.json
        
        if not data or 'description' not in data:
            return jsonify({
                'success': False,
                'error': 'Description is required'
            }), 400
        
        description = data['description']
        category = data.get('category', '')
        
        if not description or not description.strip():
            return jsonify({
                'success': False,
                'error': 'Description cannot be empty'
            }), 400
        
        # Combine description and category for better prediction
        text = f"{description} {category}"
        result = priority_predictor.predict(text)
        
        return jsonify({
            'success': True,
            'data': {
                'priority': result['priority'],
                'confidence': round(result['confidence'], 3)
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/predict/combined', methods=['POST'])
def predict_combined():
    """Predict both category and priority"""
    try:
        data = request.json
        
        if not data or 'description' not in data:
            return jsonify({
                'success': False,
                'error': 'Description is required'
            }), 400
        
        description = data['description']
        
        if not description or not description.strip():
            return jsonify({
                'success': False,
                'error': 'Description cannot be empty'
            }), 400
        
        # Get category
        category_result = category_classifier.predict(description)
        
        # Get priority using predicted category
        priority_text = f"{description} {category_result['category']}"
        priority_result = priority_predictor.predict(priority_text)
        
        return jsonify({
            'success': True,
            'data': {
                'category': category_result['category'],
                'category_confidence': round(category_result['confidence'], 3),
                'priority': priority_result['priority'],
                'priority_confidence': round(priority_result['confidence'], 3),
                'top_categories': [(cat, round(float(prob), 3)) for cat, prob in category_result['top_3']]
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/find_similar', methods=['POST'])
def find_similar():
    """Find similar issues using text similarity"""
    try:
        data = request.json
        
        if not data or 'description' not in data:
            return jsonify({
                'success': False,
                'error': 'Description is required'
            }), 400
        
        new_description = data['description']
        existing_issues = data.get('existing_issues', [])
        
        if not new_description or not new_description.strip():
            return jsonify({
                'success': False,
                'error': 'Description cannot be empty'
            }), 400
        
        if not existing_issues:
            return jsonify({
                'success': True,
                'data': {'similar_issues': []}
            })
        
        # Vectorize new description
        new_vector = category_classifier.vectorizer.transform([
            category_classifier.preprocess_text(new_description)
        ])
        
        # Vectorize existing issues
        existing_descriptions = [issue['description'] for issue in existing_issues]
        existing_vectors = category_classifier.vectorizer.transform([
            category_classifier.preprocess_text(desc) for desc in existing_descriptions
        ])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(new_vector, existing_vectors)[0]
        
        # Find similar issues (similarity > 0.6)
        similar_indices = np.where(similarities > 0.6)[0]
        
        similar_issues = []
        for idx in similar_indices:
            similar_issues.append({
                'issue_id': existing_issues[idx]['id'],
                'title': existing_issues[idx]['title'],
                'similarity_score': round(float(similarities[idx]), 3)
            })
        
        # Sort by similarity
        similar_issues = sorted(similar_issues, key=lambda x: x['similarity_score'], reverse=True)
        
        return jsonify({
            'success': True,
            'data': {
                'similar_issues': similar_issues[:5]  # Top 5
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 ML PREDICTION SERVICE")
    print("=" * 60)
    print("\n📡 Server starting on http://localhost:5001")
    print("\n🔗 Available endpoints:")
    print("  GET  /health")
    print("  POST /predict/category")
    print("  POST /predict/priority")
    print("  POST /predict/combined")
    print("  POST /find_similar")
    print("\n" + "=" * 60 + "\n")
    
    app.run(host='0.0.0.0', port=5001, debug=True)