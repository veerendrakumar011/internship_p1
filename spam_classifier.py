import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from data_preprocessing import TextPreprocessor
from models import SpamClassifierModel, EnsembleSpamClassifier
from evaluation import ModelEvaluator
import os

class SpamClassifier:
    """
    Main spam classification system that integrates preprocessing, 
    training, evaluation, and prediction functionality.
    """
    
    def __init__(self):
        """
        Initialize the spam classifier system.
        """
        self.preprocessor = TextPreprocessor()
        self.nb_model = SpamClassifierModel('naive_bayes')
        self.svm_model = SpamClassifierModel('svm')
        self.ensemble_model = EnsembleSpamClassifier()
        self.evaluator = ModelEvaluator()
        
        self.data = None
        self.processed_data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.is_trained = False
        self.is_data_loaded = False
    
    def load_data(self, filepath, text_column='text', label_column='label'):
        """
        Load email data from a CSV file.
        
        Args:
            filepath (str): Path to the CSV file
            text_column (str): Name of the text column
            label_column (str): Name of the label column
        """
        try:
            # Load the data
            self.data = pd.read_csv(filepath)
            
            # Validate required columns
            if text_column not in self.data.columns:
                raise ValueError(f"Text column '{text_column}' not found in the dataset")
            if label_column not in self.data.columns:
                raise ValueError(f"Label column '{label_column}' not found in the dataset")
            
            # Keep only required columns and rename them
            self.data = self.data[[text_column, label_column]].copy()
            self.data.columns = ['text', 'label']
            
            # Validate labels
            unique_labels = self.data['label'].unique()
            if not all(label in [0, 1] for label in unique_labels):
                print(f"Warning: Labels should be 0 (ham) or 1 (spam). Found: {unique_labels}")
                # Try to convert string labels to numeric
                if 'spam' in str(unique_labels).lower() or 'ham' in str(unique_labels).lower():
                    self.data['label'] = self.data['label'].apply(
                        lambda x: 1 if str(x).lower() == 'spam' else 0
                    )
            
            # Remove missing values
            initial_count = len(self.data)
            self.data = self.data.dropna(subset=['text', 'label'])
            final_count = len(self.data)
            
            if initial_count != final_count:
                print(f"Removed {initial_count - final_count} rows with missing values")
            
            print(f"Data loaded successfully!")
            print(f"Dataset shape: {self.data.shape}")
            print(f"Class distribution:")
            print(self.data['label'].value_counts().rename({0: 'Ham', 1: 'Spam'}))
            
            self.is_data_loaded = True
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            raise
    
    def load_sample_data(self):
        """
        Load a sample dataset for demonstration purposes.
        """
        # Sample spam and ham emails
        sample_data = {
            'text': [
                # Ham emails
                "Hey, are we still on for lunch tomorrow?",
                "Can you send me the report by end of day?",
                "Thanks for your help with the project!",
                "Meeting rescheduled to 3 PM today.",
                "Please review the attached document.",
                "Happy birthday! Hope you have a great day.",
                "The package has been delivered to your address.",
                "Your order #12345 has been shipped.",
                "Don't forget about the team meeting tomorrow.",
                "I'll call you back in a few minutes.",
                
                # Spam emails
                "CONGRATULATIONS! You've won $1000000 in our lottery!",
                "FREE VIAGRA! Limited time offer - click now!",
                "URGENT: Your account will be suspended unless you act immediately!",
                "Make money fast! Work from home and earn $5000 per week!",
                "You've been selected for a special prize! Claim now!",
                "Cheap Rolex watches! 90% off today only!",
                "Weight loss miracle! Lose 20 pounds in one week!",
                "Hot singles in your area want to meet you tonight!",
                "FREE iPhone! Just pay shipping and handling!",
                "Your computer is infected! Download our antivirus now!"
            ],
            'label': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        }
        
        self.data = pd.DataFrame(sample_data)
        print("Sample data loaded for demonstration!")
        print(f"Dataset shape: {self.data.shape}")
        print(f"Class distribution:")
        print(self.data['label'].value_counts().rename({0: 'Ham', 1: 'Spam'}))
        
        self.is_data_loaded = True
    
    def preprocess_data(self, use_stemming=True, use_lemmatization=False):
        """
        Preprocess the loaded data.
        
        Args:
            use_stemming (bool): Whether to apply stemming
            use_lemmatization (bool): Whether to apply lemmatization
        """
        if not self.is_data_loaded:
            raise ValueError("Data must be loaded before preprocessing")
        
        print("Preprocessing data...")
        
        # Preprocess the text data
        self.processed_data = self.preprocessor.preprocess_dataframe(
            self.data, 
            use_stemming=use_stemming, 
            use_lemmatization=use_lemmatization
        )
        
        print(f"Preprocessing completed!")
        print(f"Processed data shape: {self.processed_data.shape}")
        
        # Show some examples of processed text
        print("\nSample of processed texts:")
        for i in range(min(3, len(self.processed_data))):
            original = self.processed_data.iloc[i]['text'][:100] + "..." if len(self.processed_data.iloc[i]['text']) > 100 else self.processed_data.iloc[i]['text']
            processed = self.processed_data.iloc[i]['processed_text'][:100] + "..." if len(self.processed_data.iloc[i]['processed_text']) > 100 else self.processed_data.iloc[i]['processed_text']
            label = "Spam" if self.processed_data.iloc[i]['label'] == 1 else "Ham"
            print(f"\nExample {i+1} ({label}):")
            print(f"Original:  {original}")
            print(f"Processed: {processed}")
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Split the data into training and testing sets.
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        if self.processed_data is None:
            raise ValueError("Data must be preprocessed before splitting")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.processed_data['processed_text'],
            self.processed_data['label'],
            test_size=test_size,
            random_state=random_state,
            stratify=self.processed_data['label']
        )
        
        print(f"Data split completed!")
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        print(f"Training class distribution:")
        print(self.y_train.value_counts().rename({0: 'Ham', 1: 'Spam'}))
        print(f"Test class distribution:")
        print(self.y_test.value_counts().rename({0: 'Ham', 1: 'Spam'}))
    
    def train_models(self):
        """
        Train all models (Naive Bayes, SVM, and Ensemble).
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be split before training")
        
        print("\n" + "="*50)
        print("TRAINING MODELS")
        print("="*50)
        
        # Train individual models
        print("\n1. Training Naive Bayes model...")
        self.nb_model.train(self.X_train.tolist(), self.y_train.tolist())
        
        print("\n2. Training SVM model...")
        self.svm_model.train(self.X_train.tolist(), self.y_train.tolist())
        
        # Train ensemble model
        print("\n3. Training Ensemble model...")
        self.ensemble_model.train(self.X_train.tolist(), self.y_train.tolist())
        
        self.is_trained = True
        print("\n" + "="*50)
        print("ALL MODELS TRAINED SUCCESSFULLY!")
        print("="*50)
    
    def evaluate_models(self, plot_results=True):
        """
        Evaluate all trained models.
        
        Args:
            plot_results (bool): Whether to generate plots
            
        Returns:
            dict: Evaluation results for all models
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before evaluation")
        
        print("\n" + "="*50)
        print("EVALUATING MODELS")
        print("="*50)
        
        # Evaluate each model
        nb_results = self.evaluator.evaluate_model(
            self.nb_model, self.X_test.tolist(), self.y_test.tolist(), "Naive Bayes"
        )
        
        svm_results = self.evaluator.evaluate_model(
            self.svm_model, self.X_test.tolist(), self.y_test.tolist(), "SVM"
        )
        
        ensemble_results = self.evaluator.evaluate_model(
            self.ensemble_model, self.X_test.tolist(), self.y_test.tolist(), "Ensemble"
        )
        
        # Compare models
        all_results = [nb_results, svm_results, ensemble_results]
        self.evaluator.compare_models(all_results)
        
        # Generate plots if requested
        if plot_results:
            print("\nGenerating evaluation plots...")
            self.evaluator.plot_confusion_matrices(all_results)
            self.evaluator.plot_roc_curves(all_results)
            self.evaluator.plot_metrics_comparison(all_results)
        
        # Generate detailed report
        report = self.evaluator.generate_detailed_report(all_results, "evaluation_report.txt")
        
        return {
            'naive_bayes': nb_results,
            'svm': svm_results,
            'ensemble': ensemble_results
        }
    
    def predict(self, email_text, model='ensemble'):
        """
        Predict whether an email is spam or ham.
        
        Args:
            email_text (str): Email text to classify
            model (str): Which model to use ('naive_bayes', 'svm', 'ensemble')
            
        Returns:
            dict: Prediction results with label and confidence
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before prediction")
        
        # Preprocess the email text
        processed_text = self.preprocessor.preprocess_text(email_text)
        
        # Select the appropriate model
        if model == 'naive_bayes':
            prediction = self.nb_model.predict([processed_text])[0]
            probability = self.nb_model.predict_proba([processed_text])[0]
        elif model == 'svm':
            prediction = self.svm_model.predict([processed_text])[0]
            probability = self.svm_model.predict_proba([processed_text])[0]
        elif model == 'ensemble':
            prediction = self.ensemble_model.predict([processed_text])[0]
            probability = self.ensemble_model.predict_proba([processed_text])[0]
        else:
            raise ValueError("model must be 'naive_bayes', 'svm', or 'ensemble'")
        
        # Format results
        result = {
            'prediction': 'Spam' if prediction == 1 else 'Ham',
            'confidence': max(probability),
            'spam_probability': probability[1],
            'ham_probability': probability[0],
            'model_used': model,
            'processed_text': processed_text
        }
        
        return result
    
    def predict_batch(self, email_texts, model='ensemble'):
        """
        Predict multiple emails at once.
        
        Args:
            email_texts (list): List of email texts to classify
            model (str): Which model to use
            
        Returns:
            list: List of prediction results
        """
        results = []
        for email_text in email_texts:
            result = self.predict(email_text, model)
            results.append(result)
        
        return results
    
    def save_models(self, filepath_prefix='spam_classifier'):
        """
        Save all trained models.
        
        Args:
            filepath_prefix (str): Prefix for saved model files
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before saving")
        
        # Save individual models
        self.nb_model.save_model(filepath_prefix)
        self.svm_model.save_model(filepath_prefix)
        
        # Save ensemble models
        self.ensemble_model.nb_model.save_model(f"{filepath_prefix}_ensemble_nb")
        self.ensemble_model.svm_model.save_model(f"{filepath_prefix}_ensemble_svm")
        
        print("All models saved successfully!")
    
    def load_models(self, filepath_prefix='spam_classifier'):
        """
        Load previously trained models.
        
        Args:
            filepath_prefix (str): Prefix for saved model files
        """
        try:
            # Load individual models
            self.nb_model.load_model(filepath_prefix)
            self.svm_model.load_model(filepath_prefix)
            
            # Load ensemble models
            self.ensemble_model.nb_model.load_model(f"{filepath_prefix}_ensemble_nb")
            self.ensemble_model.svm_model.load_model(f"{filepath_prefix}_ensemble_svm")
            
            self.ensemble_model.is_trained = True
            self.is_trained = True
            
            print("All models loaded successfully!")
            
        except Exception as e:
            print(f"Error loading models: {str(e)}")
            raise
    
    def get_feature_importance(self, model_type='naive_bayes', top_n=20):
        """
        Get most important features (words) for spam detection.
        
        Args:
            model_type (str): Which model to analyze
            top_n (int): Number of top features to return
            
        Returns:
            dict: Feature importance information
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before feature analysis")
        
        if model_type == 'naive_bayes':
            model = self.nb_model.model
            vectorizer = self.nb_model.vectorizer
        elif model_type == 'svm':
            model = self.svm_model.model
            vectorizer = self.svm_model.vectorizer
        else:
            raise ValueError("model_type must be 'naive_bayes' or 'svm'")
        
        # Get feature names
        feature_names = vectorizer.get_feature_names_out()
        
        if model_type == 'naive_bayes':
            # For Naive Bayes, look at feature probabilities
            spam_prob = model.feature_log_prob_[1]  # Spam class
            ham_prob = model.feature_log_prob_[0]   # Ham class
            
            # Calculate odds ratio
            odds_ratio = np.exp(spam_prob - ham_prob)
            
            # Get top features
            top_indices = np.argsort(odds_ratio)[-top_n:][::-1]
            top_features = [(feature_names[i], odds_ratio[i]) for i in top_indices]
            
        else:  # SVM
            # For SVM, use coefficients
            if hasattr(model, 'coef_'):
                coef = model.coef_[0]
                top_indices = np.argsort(coef)[-top_n:][::-1]
                top_features = [(feature_names[i], coef[i]) for i in top_indices]
            else:
                return {"error": "SVM model does not have feature coefficients"}
        
        return {
            'model_type': model_type,
            'top_features': top_features,
            'feature_names': feature_names
        }
