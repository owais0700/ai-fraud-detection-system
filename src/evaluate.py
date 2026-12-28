"""Evaluation metrics, computed honestly from predictions.

For fraud, accuracy alone is misleading: if 95% transactions are
genuine, saying "not fraud" always gives 95% accuracy and catches
zero fraud. So we also report precision, recall, F1 and ROC-AUC.
"""


def confusion_matrix(y_true, y_pred):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    return tp, fp, tn, fn


def roc_auc(y_true, scores):
    """Probability that a random fraud scores higher than a random genuine."""
    pairs = sorted(zip(scores, y_true))
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.0
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2.0   # ranks start at 1, ties share rank
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += average_rank
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def evaluate(y_true, scores, threshold=0.5):
    y_pred = [1 if s >= threshold else 0 for s in scores]
    tp, fp, tn, fn = confusion_matrix(y_true, y_pred)
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc(y_true, scores), 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "test_size": len(y_true),
        "fraud_in_test": sum(y_true),
    }
