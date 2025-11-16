"""
Example usage of the Spam Email Classifier.

This script demonstrates how to use the spam classifier for:
1. Loading and preprocessing data
2. Training models
3. Making predictions
4. Evaluating performance
5. Feature importance analysis
"""

from spam_classifier import SpamClassifier
import pandas as pd

def main():
    """
    Main function demonstrating the spam classifier usage.
    """
    print("🚀 Spam Email Classifier - Example Usage")
    print("=" * 50)
    
    # Initialize the classifier
    classifier = SpamClassifier()
    
    # Option 1: Load sample data (for demonstration)
    print("\n📁 Loading sample data...")
    classifier.load_sample_data()
    
    # Option 2: Load your own data (uncomment to use)
    # print("\n📁 Loading custom data...")
    # classifier.load_data('path/to/your/emails.csv')
    
    # Preprocess the data
    print("\n🔧 Preprocessing data...")
    classifier.preprocess_data(use_stemming=True, use_lemmatization=False)
    
    # Split data into training and testing sets
    print("\n✂️ Splitting data...")
    classifier.split_data(test_size=0.3, random_state=42)
    
    # Train all models
    print("\n🏋️ Training models...")
    classifier.train_models()
    
    # Evaluate models
    print("\n📊 Evaluating models...")
    results = classifier.evaluate_models(plot_results=False)  # Set to True to see plots
    
    # Save models for future use
    print("\n💾 Saving models...")
    classifier.save_models('example_models')
    
    # Example predictions
    print("\n🔮 Making predictions on sample emails...")
    
    # Test emails
    test_emails = [
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!",
        "Hey John, can we reschedule our meeting for tomorrow afternoon?",
        "URGENT: Your account has been suspended. Please verify your information immediately.",
        "Thanks for sending the report. I'll review it and get back to you by Monday.",
        "FREE VIAGRA! Limited time special offer - 90% discount today only!",
        "The project deadline has been extended to next Friday. Please update your schedules."
    ]
    
    # Predict using ensemble model
    print("\nPredictions using Ensemble Model:")
    print("-" * 60)
    for i, email in enumerate(test_emails, 1):
        result = classifier.predict(email, model='ensemble')
        print(f"\nEmail {i}:")
        print(f"Text: {email[:80]}..." if len(email) > 80 else f"Text: {email}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Spam Probability: {result['spam_probability']:.3f}")
    
    # Compare model predictions
    print("\n🆚 Model Comparison on a Single Email:")
    print("-" * 60)
    test_email = "WINNER! You've been selected for a free iPhone 14. Claim your prize now!"
    
    models = ['naive_bayes', 'svm', 'ensemble']
    for model in models:
        result = classifier.predict(test_email, model=model)
        print(f"{model.title():12}: {result['prediction']} (Confidence: {result['confidence']:.3f})")
    
    # Feature importance analysis
    print("\n🔍 Feature Importance Analysis:")
    print("-" * 60)
    
    # Get top spam indicators from Naive Bayes
    nb_features = classifier.get_feature_importance('naive_bayes', top_n=10)
    print("\nTop 10 Spam Indicators (Naive Bayes):")
    for word, score in nb_features['top_features']:
        print(f"  {word:15}: {score:.3f}")
    
    # Get top spam indicators from SVM
    try:
        svm_features = classifier.get_feature_importance('svm', top_n=10)
        print("\nTop 10 Spam Indicators (SVM):")
        for word, score in svm_features['top_features']:
            print(f"  {word:15}: {float(score):.3f}")
    except Exception as e:
        print(f"\nSVM feature analysis failed: {str(e)}")
        print("This is normal for some SVM configurations.")
    
    # Batch prediction example
    print("\n📦 Batch Prediction Example:")
    print("-" * 60)
    batch_emails = [
        "Limited time offer! Get 50% off on all products today!",
        "Please find attached the quarterly report for your review.",
        "You have been chosen for a special prize. Click to claim!",
        "Meeting reminder: Team standup at 10 AM tomorrow."
    ]
    
    batch_results = classifier.predict_batch(batch_emails, model='ensemble')
    for i, (email, result) in enumerate(zip(batch_emails, batch_results), 1):
        print(f"Email {i}: {result['prediction']:4} ({result['confidence']:.3f}) - {email[:50]}...")
    
    print("\n✅ Example completed successfully!")
    print("\nNext steps:")
    print("1. Try with your own email dataset")
    print("2. Experiment with different preprocessing parameters")
    print("3. Fine-tune model hyperparameters")
    print("4. Deploy the trained models in production")

def interactive_demo():
    """
    Interactive demo for testing custom emails.
    """
    print("\n🎮 Interactive Spam Classifier Demo")
    print("=" * 50)
    print("Type 'quit' to exit the demo")
    
    # Initialize and load pre-trained models
    classifier = SpamClassifier()
    
    # Load sample data and train models
    classifier.load_sample_data()
    classifier.preprocess_data()
    classifier.split_data()
    classifier.train_models()
    
    while True:
        print("\n" + "-"*50)
        user_input = input("Enter an email to classify (or 'quit' to exit): ")
        
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break
        
        if not user_input.strip():
            print("⚠️ Please enter some text.")
            continue
        
        # Make prediction
        result = classifier.predict(user_input, model='ensemble')
        
        # Display results
        print(f"\n📧 Classification Results:")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Spam Probability: {result['spam_probability']:.3f}")
        print(f"Ham Probability: {result['ham_probability']:.3f}")
        
        # Show model comparison
        print(f"\n🆚 Model Comparison:")
        for model in ['naive_bayes', 'svm', 'ensemble']:
            model_result = classifier.predict(user_input, model=model)
            print(f"{model.title():12}: {model_result['prediction']} ({model_result['confidence']:.3f})")

def performance_benchmark():
    """
    Benchmark the performance of different models.
    """
    print("\n⚡ Performance Benchmark")
    print("=" * 50)
    
    classifier = SpamClassifier()
    
    # Load and prepare data
    classifier.load_sample_data()
    classifier.preprocess_data()
    classifier.split_data(test_size=0.2)
    
    # Train models
    classifier.train_models()
    
    # Evaluate with plots
    results = classifier.evaluate_models(plot_results=True)
    
    # Print summary
    print("\n📊 Performance Summary:")
    print("-" * 40)
    for model_name, result in results.items():
        print(f"{model_name.title():12}: {result['accuracy']:.4f} accuracy, "
              f"{result['f1_score']:.4f} F1-score")
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1]['f1_score'])
    print(f"\n🏆 Best Model: {best_model[0].title()} (F1: {best_model[1]['f1_score']:.4f})")

if __name__ == "__main__":
    # Run the main example
    main()
    
    # Uncomment to run interactive demo
    # interactive_demo()
    
    # Uncomment to run performance benchmark
    # performance_benchmark()
