# Spam Email Classifier

A machine learning project that implements spam email detection using Naive Bayes and Support Vector Machine (SVM) classifiers.

## Features

- **Text Preprocessing**: Advanced text cleaning and normalization
- **Feature Extraction**: TF-IDF vectorization for email content
- **Multiple Classifiers**: 
  - Naive Bayes (MultinomialNB)
  - Support Vector Machine (SVM)
- **Model Evaluation**: Comprehensive metrics and visualization
- **Prediction Interface**: Easy-to-use prediction for new emails

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Models

```python
from spam_classifier import SpamClassifier

# Initialize classifier
classifier = SpamClassifier()

# Load and preprocess data
classifier.load_data('path/to/emails.csv')

# Train both models
classifier.train_models()

# Evaluate performance
classifier.evaluate_models()
```

### Making Predictions

```python
# Predict on new email
email_text = "Congratulations! You've won a $1000 prize..."
prediction = classifier.predict(email_text)
print(f"Classification: {prediction}")
```

## Project Structure

```
spam-email-classifier/
├── spam_classifier.py      # Main classifier implementation
├── data_preprocessing.py   # Text preprocessing utilities
├── models.py              # ML model implementations
├── evaluation.py          # Model evaluation metrics
├── example_usage.py       # Example usage and testing
├── requirements.txt       # Python dependencies
└── README.md             # Project documentation
```

## Dataset Format

The classifier expects a CSV file with the following structure:
- `text`: Email content
- `label`: 0 for ham (not spam), 1 for spam

## Performance

Both models achieve high accuracy on standard spam datasets:
- Naive Bayes: ~95-98% accuracy
- SVM: ~96-99% accuracy

## Dependencies

- NumPy
- Pandas
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
