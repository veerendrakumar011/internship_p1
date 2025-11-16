import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pandas as pd
import numpy as np

class TextPreprocessor:
    """
    A comprehensive text preprocessing class for email spam detection.
    Handles cleaning, normalization, and feature extraction from email text.
    """
    
    def __init__(self):
        # Download NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
            
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
        
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """
        Clean and preprocess email text.
        
        Args:
            text (str): Raw email text
            
        Returns:
            str: Cleaned and preprocessed text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove numbers and special characters (keep spaces)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_text(self, text):
        """
        Tokenize text into words.
        
        Args:
            text (str): Cleaned text
            
        Returns:
            list: List of tokens
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """
        Remove stopwords from tokens.
        
        Args:
            tokens (list): List of tokens
            
        Returns:
            list: List of tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens):
        """
        Apply stemming to tokens.
        
        Args:
            tokens (list): List of tokens
            
        Returns:
            list: List of stemmed tokens
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def lemmatize_tokens(self, tokens):
        """
        Apply lemmatization to tokens.
        
        Args:
            tokens (list): List of tokens
            
        Returns:
            list: List of lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess_text(self, text, use_stemming=True, use_lemmatization=False):
        """
        Complete preprocessing pipeline for email text.
        
        Args:
            text (str): Raw email text
            use_stemming (bool): Whether to apply stemming
            use_lemmatization (bool): Whether to apply lemmatization
            
        Returns:
            str: Preprocessed text
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize_text(cleaned_text)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Apply stemming/lemmatization
        if use_stemming:
            tokens = self.stem_tokens(tokens)
        elif use_lemmatization:
            tokens = self.lemmatize_tokens(tokens)
        
        # Join tokens back to text
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def preprocess_dataframe(self, df, text_column='text', use_stemming=True, use_lemmatization=False):
        """
        Preprocess a DataFrame of emails.
        
        Args:
            df (pd.DataFrame): DataFrame containing emails
            text_column (str): Name of the text column
            use_stemming (bool): Whether to apply stemming
            use_lemmatization (bool): Whether to apply lemmatization
            
        Returns:
            pd.DataFrame: DataFrame with preprocessed text
        """
        df_copy = df.copy()
        
        # Apply preprocessing to each text
        df_copy['processed_text'] = df_copy[text_column].apply(
            lambda x: self.preprocess_text(x, use_stemming, use_lemmatization)
        )
        
        # Remove empty processed texts
        df_copy = df_copy[df_copy['processed_text'].str.len() > 0]
        
        return df_copy
    
    def extract_email_features(self, text):
        """
        Extract additional features from email text.
        
        Args:
            text (str): Raw email text
            
        Returns:
            dict: Dictionary of extracted features
        """
        features = {}
        
        # Count URLs
        features['url_count'] = len(re.findall(r'http\S+|www\S+|https\S+', text))
        
        # Count email addresses
        features['email_count'] = len(re.findall(r'\S+@\S+', text))
        
        # Count HTML tags
        features['html_tag_count'] = len(re.findall(r'<.*?>', text))
        
        # Count uppercase words
        features['uppercase_word_count'] = len(re.findall(r'\b[A-Z]{2,}\b', text))
        
        # Count exclamation marks
        features['exclamation_count'] = text.count('!')
        
        # Count dollar signs (often used in spam)
        features['dollar_count'] = text.count('$')
        
        # Count numbers
        features['number_count'] = len(re.findall(r'\d+', text))
        
        # Text length
        features['text_length'] = len(text)
        
        # Count of spam trigger words
        spam_words = ['free', 'win', 'prize', 'money', 'cash', 'offer', 'deal', 
                      'limited', 'urgent', 'congratulations', 'winner', 'click', 
                      'buy', 'now', 'discount', 'save', 'bonus', 'gift']
        text_lower = text.lower()
        features['spam_word_count'] = sum(1 for word in spam_words if word in text_lower)
        
        return features
