# ml-service/scripts/train_category_classifier.py
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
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
        self.vectorizer = None
        self.label_encoder = None
        self.model = None
        self.stemmer = PorterStemmer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        # Lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize and remove stopwords
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]
        
        return ' '.join(words)
    
    def train(self, X_train, y_train):
        """Train the classifier"""
        
        # Preprocess training data
        print("🔄 Preprocessing training data...")
        X_train_processed = [self.preprocess_text(text) for text in X_train]
        
        # Create TF-IDF vectorizer
        print("🔄 Creating TF-IDF features...")
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),  # Unigrams and bigrams
            min_df=2,
            max_df=0.8
        )
        X_train_vectors = self.vectorizer.fit_transform(X_train_processed)
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        # Train multiple models and choose best
        print("🔄 Training models...")
        models = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        best_accuracy = 0
        best_model_name = None
        
        for name, model in models.items():
            model.fit(X_train_vectors, y_train_encoded)
            train_accuracy = accuracy_score(y_train_encoded, model.predict(X_train_vectors))
            print(f"  {name}: {train_accuracy:.4f}")
            
            if train_accuracy > best_accuracy:
                best_accuracy = train_accuracy
                best_model_name = name
                self.model = model
        
        print(f"\n✅ Best model: {best_model_name} with accuracy {best_accuracy:.4f}")
    
    def predict(self, text):
        """Predict category for new text"""
        if not self.model:
            raise ValueError("Model not trained yet!")
        
        # Preprocess
        text_processed = self.preprocess_text(text)
        
        # Vectorize
        text_vector = self.vectorizer.transform([text_processed])
        
        # Predict
        prediction_encoded = self.model.predict(text_vector)[0]
        prediction_proba = self.model.predict_proba(text_vector)[0]
        
        # Decode
        category = self.label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(max(prediction_proba))
        
        # Get top 3 predictions
        top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
        top_3_categories = self.label_encoder.inverse_transform(top_3_indices)
        top_3_probabilities = prediction_proba[top_3_indices]
        
        return {
            'category': category,
            'confidence': confidence,
            'top_3': list(zip(top_3_categories, top_3_probabilities))
        }
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        # Preprocess
        X_test_processed = [self.preprocess_text(text) for text in X_test]
        X_test_vectors = self.vectorizer.transform(X_test_processed)
        
        # Encode labels
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # Predict
        y_pred = self.model.predict(X_test_vectors)
        
        # Metrics
        accuracy = accuracy_score(y_test_encoded, y_pred)
        
        print("\n📊 Classification Report:")
        print(classification_report(
            y_test_encoded, 
            y_pred, 
            target_names=self.label_encoder.classes_
        ))
        
        print(f"\n✅ Test Accuracy: {accuracy:.4f}")
        
        return accuracy
    
    def save(self, base_dir):
        """Save trained model"""
        base_path = Path(base_dir)
        base_path.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.model, base_path / 'model.pkl')
        joblib.dump(self.vectorizer, base_path / 'vectorizer.pkl')
        joblib.dump(self.label_encoder, base_path / 'encoder.pkl')
        
        print(f"\n✅ Model saved to {base_path}")
    
    def load(self, base_dir):
        """Load trained model"""
        base_path = Path(base_dir)
        
        self.model = joblib.load(base_path / 'model.pkl')
        self.vectorizer = joblib.load(base_path / 'vectorizer.pkl')
        self.label_encoder = joblib.load(base_path / 'encoder.pkl')
        
        print(f"✅ Model loaded from {base_path}")


def main():
    # Get paths
    script_dir = Path(__file__).parent.parent
    data_file = script_dir / 'data' / 'training_data.csv'
    models_dir = script_dir / 'models'
    
    # Load data
    print(f"📂 Loading training data from: {data_file}")
    
    if not data_file.exists():
        print(f"❌ Error: {data_file} not found!")
        print("Please run 'python scripts/prepare_data.py' first")
        return
    
    df = pd.read_csv(data_file)
    print(f"✅ Loaded {len(df)} samples\n")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['description'], 
        df['category'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['category']
    )
    
    print(f"📊 Training samples: {len(X_train)}")
    print(f"📊 Test samples: {len(X_test)}\n")
    
    # Create and train classifier
    print("=" * 60)
    print("🤖 TRAINING CATEGORY CLASSIFIER")
    print("=" * 60 + "\n")
    
    classifier = IssueClassifier()
    classifier.train(X_train.values, y_train.values)
    
    # Evaluate
    print("\n" + "=" * 60)
    print("📊 EVALUATING ON TEST SET")
    print("=" * 60)
    classifier.evaluate(X_test.values, y_test.values)
    
    # Save model
    classifier.save(models_dir / 'category_classifier')
    
    # Test predictions
    print("\n" + "=" * 60)
    print("🧪 TESTING PREDICTIONS")
    print("=" * 60 + "\n")
    
    test_cases = [
        "water is leaking from bathroom tap",
        "wifi not connecting in my room",
        "food quality is very bad today",
        "light bulb needs replacement",
        "emergency gas leak in kitchen",
        "cockroaches everywhere need pest control"
    ]
    
    for test_text in test_cases:
        result = classifier.predict(test_text)
        print(f"Input: {test_text}")
        print(f"Predicted: {result['category']} (confidence: {result['confidence']:.2f})")
        print(f"Top 3: {[(cat, f'{prob:.2f}') for cat, prob in result['top_3']]}\n")
    
    print("=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()