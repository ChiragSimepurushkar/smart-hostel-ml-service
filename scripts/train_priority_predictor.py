# ml-service/scripts/train_priority_predictor.py
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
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

print("✅ NLTK data ready\n")


class PriorityPredictor:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        self.label_encoder = LabelEncoder()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.stemmer = PorterStemmer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]
        return ' '.join(words)
    
    def train(self, X_train, y_train):
        """Train priority predictor"""
        # Preprocess
        print("🔄 Preprocessing training data...")
        X_train_processed = [self.preprocess_text(text) for text in X_train]
        
        # Vectorize
        print("🔄 Creating TF-IDF features...")
        X_train_vectors = self.vectorizer.fit_transform(X_train_processed)
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        # Train
        print("🔄 Training Random Forest model...")
        self.model.fit(X_train_vectors, y_train_encoded)
        
        # Training accuracy
        train_acc = accuracy_score(y_train_encoded, self.model.predict(X_train_vectors))
        print(f"✅ Training Accuracy: {train_acc:.4f}")
    
    def predict(self, text):
        """Predict priority"""
        # Preprocess
        text_processed = self.preprocess_text(text)
        
        # Vectorize
        text_vector = self.vectorizer.transform([text_processed])
        
        # Predict
        prediction_encoded = self.model.predict(text_vector)[0]
        prediction_proba = self.model.predict_proba(text_vector)[0]
        
        # Decode
        priority = self.label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(max(prediction_proba))
        
        return {
            'priority': priority,
            'confidence': confidence
        }
    
    def evaluate(self, X_test, y_test):
        """Evaluate on test set"""
        # Preprocess
        X_test_processed = [self.preprocess_text(text) for text in X_test]
        X_test_vectors = self.vectorizer.transform(X_test_processed)
        
        # Encode
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # Predict
        y_pred = self.model.predict(X_test_vectors)
        
        # Metrics
        accuracy = accuracy_score(y_test_encoded, y_pred)
        
        print("\n📊 Classification Report:")
        print(classification_report(y_test_encoded, y_pred, 
                                    target_names=self.label_encoder.classes_))
        
        print(f"\n✅ Test Accuracy: {accuracy:.4f}")
        
        return accuracy
    
    def save(self, base_dir):
        """Save model"""
        base_path = Path(base_dir)
        base_path.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.model, base_path / 'model.pkl')
        joblib.dump(self.vectorizer, base_path / 'vectorizer.pkl')
        joblib.dump(self.label_encoder, base_path / 'encoder.pkl')
        
        print(f"\n✅ Model saved to {base_path}")
    
    def load(self, base_dir):
        """Load model"""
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
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['description'], 
        df['priority'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['priority']
    )
    
    print(f"📊 Training samples: {len(X_train)}")
    print(f"📊 Test samples: {len(X_test)}\n")
    
    # Train
    print("=" * 60)
    print("🤖 TRAINING PRIORITY PREDICTOR")
    print("=" * 60 + "\n")
    
    predictor = PriorityPredictor()
    predictor.train(X_train.values, y_train.values)
    
    # Evaluate
    print("\n" + "=" * 60)
    print("📊 EVALUATING ON TEST SET")
    print("=" * 60)
    predictor.evaluate(X_test.values, y_test.values)
    
    # Save
    predictor.save(models_dir / 'priority_predictor')
    
    # Test
    print("\n" + "=" * 60)
    print("🧪 TESTING PREDICTIONS")
    print("=" * 60 + "\n")
    
    test_cases = [
        "water leaking please fix soon",
        "emergency gas leak need help immediately",
        "wifi slow need restart",
        "dangerous electrical short circuit sparking",
        "room needs painting",
    ]
    
    for test_text in test_cases:
        result = predictor.predict(test_text)
        print(f"Input: {test_text}")
        print(f"Priority: {result['priority']} (confidence: {result['confidence']:.2f})\n")
    
    print("=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()