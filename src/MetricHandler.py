from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, average_precision_score, roc_auc_score
import numpy as np

# Metric Functions -----------------------------------------
def MetricHandler(y_true, y_pred):
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()  # Convert to list for easier serialization
    }
    return metrics

def PrintMetrics(metrics):
    for key, value in metrics.items():
        print(f"{key}: {value}")

def GetMetricNames():
    return ['accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix']
# Metric Functions -----------------------------------------

# Advanced Metric Functions --------------------------------
def CompareMetrics(metrics1, metrics2):
    comparison = {}
    for key in metrics1.keys():
        if key != 'confusion_matrix':  # Skip confusion matrix for direct comparison
            comparison[key] = {
                'model_1': metrics1[key],
                'model_2': metrics2[key],
                'difference': metrics1[key] - metrics2[key]
            }
    return comparison

def PrintComparison(comparison):
    for key, value in comparison.items():
        print(f"{key}: Model 1 = {value['model_1']}, Model 2 = {value['model_2']}, Difference = {value['difference']}")

def AverageMetrics(metrics_list):
    avg_metrics = {}
    n = len(metrics_list)
    for key in metrics_list[0].keys():
        if key != 'confusion_matrix':  # Skip confusion matrix for averaging
            avg_metrics[key] = sum(m[key] for m in metrics_list) / n
    return avg_metrics

def PrintAverageMetrics(avg_metrics):
    print("Average Metrics:")
    for key, value in avg_metrics.items():
        print(f"{key}: {value}")
# Advanced Metric Functions --------------------------------

# Confusion Matrix ------------------------------------
def GetConfusionMatrix(metrics):
    return np.array(metrics['confusion_matrix'])
# Confusion Matrix ------------------------------------

# ROC and PR AUC ------------------------------------
def ROC_AUC(y_true, y_scores):
    return roc_auc_score(y_true, y_scores)

def PR_AUC(y_true, y_scores):
    return average_precision_score(y_true, y_scores)

def GetTopKPredictions(y_scores, k=5):
    top_k_indices = np.argsort(y_scores)[-k:][::-1]
    return top_k_indices

def GetBottomKPredictions(y_scores, k=5):
    bottom_k_indices = np.argsort(y_scores)[:k]
    return bottom_k_indices

def ThresholdMetrics(y_scores, threshold=0.5):
    y_pred = (y_scores >= threshold).astype(int)
    return y_pred

def BinarizeLabels(y, positive_class):
    return (y == positive_class).astype(int)
# ROC and PR AUC ------------------------------------






