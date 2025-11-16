import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import os

class SpamClassifierModel:
    """
    Base class for spam classification models.
    """
    
    def __init__(self, model_type='naive_bayes'):
        """
        Initialize the classifier.
        
        Args:
            model_type (str): Type of model ('naive_bayes' or 'svm')
        """
        self.model_type = model_type
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.model = None
        self.is_trained = False
        
        # Initialize the appropriate model
        if model_type == 'naive_bayes':
            self.model = MultinomialNB(alpha=1.0)
        elif model_type == 'svm':
            self.model = SVC(kernel='linear', probability=True, random_state=42)
        else:
            raise ValueError("model_type must be 'naive_bayes' or 'svm'")
    
    def prepare_data(self, texts, labels):
        """
        Prepare data for training by vectorizing text.
        
        Args:
            texts (list): List of email texts
            labels (list): List of corresponding labels (0 for ham, 1 for spam)
            
        Returns:
            tuple: (X_vectorized, y) where X is the feature matrix and y is labels
        """
        # Vectorize the text data
        X = self.vectorizer.fit_transform(texts)
        y = np.array(labels)
        
        return X, y
    
    def train(self, texts, labels):
        """
        Train the spam classifier.
        
        Args:
            texts (list): List of email texts
            labels (list): List of corresponding labels (0 for ham, 1 for spam)
        """
        # Prepare data
        X, y = self.prepare_data(texts, labels)
        
        # Train the model
        self.model.fit(X, y)
        self.is_trained = True
        
        print(f"{self.model_type.replace('_', ' ').title()} model trained successfully!")
    
    def predict(self, texts):
        """
        Make predictions on new texts.
        
        Args:
            texts (str or list): Email text(s) to classify
            
        Returns:
            list: Predictions (0 for ham, 1 for spam)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
        
        # Vectorize the texts
        X = self.vectorizer.transform(texts)
        
        # Make predictions
        predictions = self.model.predict(X)
        
        return predictions.tolist()
    
    def predict_proba(self, texts):
        """
        Get prediction probabilities.
        
        Args:
            texts (str or list): Email text(s) to classify
            
        Returns:
            list: Prediction probabilities [[p_ham, p_spam], ...]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
        
        # Vectorize the texts
        X = self.vectorizer.transform(texts)
        
        # Get probabilities
        probabilities = self.model.predict_proba(X)
        
        return probabilities.tolist()
    
    def evaluate(self, texts, labels):
        """
        Evaluate the model on test data.
        
        Args:
            texts (list): Test email texts
            labels (list): True labels
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        predictions = self.predict(texts)
        probabilities = self.predict_proba(texts)
        
        # Calculate metrics
        accuracy = accuracy_score(labels, predictions)
        report = classification_report(labels, predictions, target_names=['Ham', 'Spam'], output_dict=True)
        cm = confusion_matrix(labels, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': predictions,
            'probabilities': probabilities
        }
        
        return metrics
    
    def cross_validate(self, texts, labels, cv=5):
        """
        Perform cross-validation on the model.
        
        Args:
            texts (list): Email texts
            labels (list): Labels
            cv (int): Number of cross-validation folds
            
        Returns:
            dict: Cross-validation results
        """
        # Prepare data
        X, y = self.prepare_data(texts, labels)
        
        # Perform cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        
        results = {
            'cv_scores': cv_scores.tolist(),
            'mean_accuracy': cv_scores.mean(),
            'std_accuracy': cv_scores.std()
        }
        
        return results
    
    def save_model(self, filepath):
        """
        Save the trained model and vectorizer.
        
        Args:
            filepath (str): Path to save the model (without extension)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Save model
        model_path = f"{filepath}_{self.model_type}_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save vectorizer
        vectorizer_path = f"{filepath}_{self.model_type}_vectorizer.pkl"
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print(f"Model and vectorizer saved successfully!")
    
    def load_model(self, filepath):
        """
        Load a trained model and vectorizer.
        
        Args:
            filepath (str): Path to the saved model (without extension)
        """
        # Load model
        model_path = f"{filepath}_{self.model_type}_model.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Load vectorizer
        vectorizer_path = f"{filepath}_{self.model_type}_vectorizer.pkl"
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")
        
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        self.is_trained = True
        print(f"Model and vectorizer loaded successfully!")

class EnsembleSpamClassifier:
    """
    Ensemble classifier that combines Naive Bayes and SVM models.
    """
    
    def __init__(self):
        """
        Initialize the ensemble classifier.
        """
        self.nb_model = SpamClassifierModel('naive_bayes')
        self.svm_model = SpamClassifierModel('svm')
        self.is_trained = False
    
    def train(self, texts, labels):
        """
        Train both models in the ensemble.
        
        Args:
            texts (list): List of email texts
            labels (list): List of corresponding labels
        """
        print("Training Naive Bayes model...")
        self.nb_model.train(texts, labels)
        
        print("Training SVM model...")
        self.svm_model.train(texts, labels)
        
        self.is_trained = True
        print("Ensemble training completed!")
    
    def predict(self, texts, voting='soft'):
        """
        Make ensemble predictions.
        
        Args:
            texts (str or list): Email text(s) to classify
            voting (str): 'soft' for probability averaging, 'hard' for majority voting
            
        Returns:
            list: Ensemble predictions
        """
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before making predictions")
        
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
        
        # Get predictions from both models
        nb_predictions = self.nb_model.predict(texts)
        svm_predictions = self.svm_model.predict(texts)
        
        if voting == 'hard':
            # Majority voting
            ensemble_predictions = []
            for nb_pred, svm_pred in zip(nb_predictions, svm_predictions):
                # Simple majority vote (in case of tie, favor spam for safety)
                if nb_pred == svm_pred:
                    ensemble_predictions.append(nb_pred)
                else:
                    ensemble_predictions.append(1)  # Default to spam in case of disagreement
            return ensemble_predictions
        
        elif voting == 'soft':
            # Probability averaging
            nb_probabilities = self.nb_model.predict_proba(texts)
            svm_probabilities = self.svm_model.predict_proba(texts)
            
            ensemble_predictions = []
            for nb_prob, svm_prob in zip(nb_probabilities, svm_probabilities):
                # Average probabilities and take argmax
                avg_prob = [(nb + svm) / 2 for nb, svm in zip(nb_prob, svm_prob)]
                ensemble_predictions.append(np.argmax(avg_prob))
            
            return ensemble_predictions
        
        else:
            raise ValueError("voting must be 'soft' or 'hard'")
    
    def predict_proba(self, texts):
        """
        Get ensemble prediction probabilities.
        
        Args:
            texts (str or list): Email text(s) to classify
            
        Returns:
            list: Ensemble probabilities
        """
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before making predictions")
        
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
        
        # Get probabilities from both models
        nb_probabilities = self.nb_model.predict_proba(texts)
        svm_probabilities = self.svm_model.predict_proba(texts)
        
        # Average probabilities
        ensemble_probabilities = []
        for nb_prob, svm_prob in zip(nb_probabilities, svm_probabilities):
            avg_prob = [(nb + svm) / 2 for nb, svm in zip(nb_prob, svm_prob)]
            ensemble_probabilities.append(avg_prob)
        
        return ensemble_probabilities
    
    def evaluate(self, texts, labels, voting='soft'):
        """
        Evaluate the ensemble model.
        
        Args:
            texts (list): Test email texts
            labels (list): True labels
            voting (str): Voting method
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before evaluation")
        
        # Make predictions
        predictions = self.predict(texts, voting)
        probabilities = self.predict_proba(texts)
        
        # Calculate metrics
        accuracy = accuracy_score(labels, predictions)
        report = classification_report(labels, predictions, target_names=['Ham', 'Spam'], output_dict=True)
        cm = confusion_matrix(labels, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': predictions,
            'probabilities': probabilities
        }
        
        return metrics
