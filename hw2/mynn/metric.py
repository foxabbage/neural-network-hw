import numpy as np

def accuracy(preds, labels):
    """
    Metric for MNIST.
    preds : [batch, D]
    labels : [batch, ]
    """
    assert preds.shape[0] == labels.shape[0]

    predict_label = np.argmax(preds, axis=-1)
    
    return (predict_label == labels).sum() / preds.shape[0] 

def confusion_matrix(preds, labels):
    """
    Metric for MNIST.
    preds : [batch, D]
    labels : [batch, ]
    """
    pred_classes = np.argmax(preds, axis=1)
    num_classes = preds.shape[1]
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    np.add.at(cm, (labels, pred_classes), 1)

    print("\nConfusion Matrix:")
    print("Rows: True Labels, Columns: Predicted Labels\n")
    
    print("     ", end="")
    for i in range(num_classes):
        print(f"{i:>5}", end="")
    print("\n" + " " * 5 + "-" * (5 * num_classes + 5))

    for i in range(num_classes):
        print(f"{i:>3} |", end="")
        for j in range(num_classes):
            print(f"{cm[i, j]:>5}", end="")
        print()
    
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")