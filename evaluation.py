import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """
    Comprehensive model evaluation and visualization for spam classification.
    """
    
    def __init__(self):
        """
        Initialize the evaluator.
        """
        self.class_names = ['Ham', 'Spam']
        plt.style.use('seaborn-v0_8')
    
    def evaluate_model(self, model, test_texts, test_labels, model_name="Model"):
        """
        Comprehensive evaluation of a spam classification model.
        
        Args:
            model: Trained model with predict and predict_proba methods
            test_texts (list): Test email texts
            test_labels (list): True labels
            model_name (str): Name of the model for reporting
            
        Returns:
            dict: Comprehensive evaluation results
        """
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print(f"{'='*50}")
        
        # Make predictions
        predictions = model.predict(test_texts)
        probabilities = model.predict_proba(test_texts)
        
        # Convert probabilities to numpy array if needed
        if isinstance(probabilities, list):
            probabilities = np.array(probabilities)
        
        # Calculate basic metrics
        accuracy = accuracy_score(test_labels, predictions)
        precision = precision_score(test_labels, predictions)
        recall = recall_score(test_labels, predictions)
        f1 = f1_score(test_labels, predictions)
        
        # Get spam probabilities (class 1)
        spam_probs = probabilities[:, 1]
        
        # Calculate ROC curve and AUC
        fpr, tpr, thresholds = roc_curve(test_labels, spam_probs)
        roc_auc = auc(fpr, tpr)
        
        # Generate classification report
        class_report = classification_report(test_labels, predictions, 
                                           target_names=self.class_names, 
                                           output_dict=True)
        
        # Generate confusion matrix
        cm = confusion_matrix(test_labels, predictions)
        
        # Compile results
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'classification_report': class_report,
            'confusion_matrix': cm,
            'predictions': predictions,
            'probabilities': probabilities,
            'roc_curve': {'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds}
        }
        
        # Print results
        self._print_evaluation_results(results)
        
        return results
    
    def _print_evaluation_results(self, results):
        """
        Print evaluation results in a formatted way.
        
        Args:
            results (dict): Evaluation results
        """
        print(f"\n📊 {results['model_name']} Performance Metrics:")
        print("-" * 40)
        print(f"Accuracy:  {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall:    {results['recall']:.4f}")
        print(f"F1-Score:  {results['f1_score']:.4f}")
        print(f"ROC AUC:   {results['roc_auc']:.4f}")
        
        print(f"\n📋 Classification Report:")
        print("-" * 40)
        report = results['classification_report']
        for class_name in self.class_names:
            if class_name in report:
                metrics = report[class_name]
                print(f"{class_name:8}: P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1-score']:.3f}")
        
        print(f"\n🔢 Confusion Matrix:")
        print("-" * 40)
        cm = results['confusion_matrix']
        print(f"              Predicted")
        print(f"              Ham  Spam")
        print(f"Actual Ham    {cm[0,0]:4d} {cm[0,1]:4d}")
        print(f"Actual Spam   {cm[1,0]:4d} {cm[1,1]:4d}")
    
    def compare_models(self, model_results_list):
        """
        Compare multiple models side by side.
        
        Args:
            model_results_list (list): List of model evaluation results
        """
        print(f"\n{'='*60}")
        print("MODEL COMPARISON")
        print(f"{'='*60}")
        
        # Create comparison table
        comparison_data = []
        for result in model_results_list:
            comparison_data.append({
                'Model': result['model_name'],
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score'],
                'ROC AUC': result['roc_auc']
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        print(df_comparison.to_string(index=False, float_format='%.4f'))
        
        # Find best model for each metric
        print(f"\n🏆 Best Models by Metric:")
        print("-" * 30)
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']:
            best_idx = df_comparison[metric].idxmax()
            best_model = df_comparison.loc[best_idx, 'Model']
            best_score = df_comparison.loc[best_idx, metric]
            print(f"{metric:8}: {best_model} ({best_score:.4f})")
    
    def plot_confusion_matrices(self, model_results_list, save_path=None):
        """
        Plot confusion matrices for multiple models.
        
        Args:
            model_results_list (list): List of model evaluation results
            save_path (str): Path to save the plot
        """
        n_models = len(model_results_list)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, result in enumerate(model_results_list):
            cm = result['confusion_matrix']
            
            # Create heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=self.class_names, 
                       yticklabels=self.class_names,
                       ax=axes[idx])
            
            axes[idx].set_title(f"{result['model_name']}\nAccuracy: {result['accuracy']:.3f}")
            axes[idx].set_xlabel('Predicted Label')
            axes[idx].set_ylabel('True Label')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curves(self, model_results_list, save_path=None):
        """
        Plot ROC curves for multiple models.
        
        Args:
            model_results_list (list): List of model evaluation results
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for idx, result in enumerate(model_results_list):
            fpr = result['roc_curve']['fpr']
            tpr = result['roc_curve']['tpr']
            roc_auc = result['roc_auc']
            color = colors[idx % len(colors)]
            
            plt.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{result['model_name']} (AUC = {roc_auc:.3f})")
        
        # Plot diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, model_results_list, save_path=None):
        """
        Plot bar chart comparing metrics across models.
        
        Args:
            model_results_list (list): List of model evaluation results
            save_path (str): Path to save the plot
        """
        # Prepare data
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        model_names = [result['model_name'] for result in model_results_list]
        
        # Create data for plotting
        data = {metric: [] for metric in metrics}
        for result in model_results_list:
            for metric in metrics:
                data[metric].append(result[metric])
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        # Plot each metric
        for idx, metric in enumerate(metrics):
            if idx < len(axes):
                bars = axes[idx].bar(model_names, data[metric], color=['skyblue', 'lightcoral', 'lightgreen'])
                axes[idx].set_title(metric.replace('_', ' ').title())
                axes[idx].set_ylim([0, 1])
                axes[idx].tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, data[metric]):
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                                  f'{value:.3f}', ha='center', va='bottom')
        
        # Remove empty subplot
        if len(metrics) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Metrics comparison saved to {save_path}")
        
        plt.show()
    
    def generate_detailed_report(self, model_results_list, save_path=None):
        """
        Generate a comprehensive evaluation report.
        
        Args:
            model_results_list (list): List of model evaluation results
            save_path (str): Path to save the report
        """
        report = []
        report.append("SPAM EMAIL CLASSIFIER - EVALUATION REPORT")
        report.append("=" * 50)
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Number of models evaluated: {len(model_results_list)}")
        report.append("")
        
        # Individual model results
        for result in model_results_list:
            report.append(f"MODEL: {result['model_name']}")
            report.append("-" * 30)
            report.append(f"Accuracy:     {result['accuracy']:.4f}")
            report.append(f"Precision:    {result['precision']:.4f}")
            report.append(f"Recall:       {result['recall']:.4f}")
            report.append(f"F1-Score:     {result['f1_score']:.4f}")
            report.append(f"ROC AUC:      {result['roc_auc']:.4f}")
            report.append("")
            
            # Confusion matrix
            cm = result['confusion_matrix']
            report.append("Confusion Matrix:")
            report.append(f"              Predicted")
            report.append(f"              Ham    Spam")
            report.append(f"Actual Ham    {cm[0,0]:4d}   {cm[0,1]:4d}")
            report.append(f"Actual Spam   {cm[1,0]:4d}   {cm[1,1]:4d}")
            report.append("")
        
        # Comparison summary
        report.append("COMPARISON SUMMARY")
        report.append("-" * 30)
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        for metric in metrics:
            best_model = max(model_results_list, key=lambda x: x[metric])
            report.append(f"Best {metric.replace('_', ' ').title()}: {best_model['model_name']} ({best_model[metric]:.4f})")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Detailed report saved to {save_path}")
        
        return report_text
