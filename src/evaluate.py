import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from data_preparation import create_data_generators

def evaluate_model(model_path, batch_size=32):
    """
    Evaluate the trained model on the test set
    
    Args:
        model_path: Path to the saved model
        batch_size: Batch size for evaluation
    """
    # Load model
    model = load_model(model_path)
    print(f"Loaded model from {model_path}")
    
    # Create data generators
    _, _, test_generator = create_data_generators(batch_size)
    
    # Evaluate model
    print("Evaluating model on test set...")
    results = model.evaluate(test_generator)
    print(f"Test Loss: {results[0]:.4f}")
    print(f"Test Accuracy: {results[1]:.4f}")
    
    # Get predictions
    y_pred = model.predict(test_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Get true labels
    y_true = test_generator.classes
    
    # Get class names
    class_names = list(test_generator.class_indices.keys())
    
    # Generate classification report
    print("\nClassification Report:")
    report = classification_report(y_true, y_pred_classes, target_names=class_names)
    print(report)
    
    # Save classification report to file
    with open('models/classification_report.txt', 'w') as f:
        f.write(report)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred_classes, class_names)
    
    # Plot sample predictions
    plot_sample_predictions(test_generator, model, class_names)

def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of classes
    """
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png')
    plt.close()
    
    print("Confusion matrix saved to models/confusion_matrix.png")

def plot_sample_predictions(test_generator, model, class_names, num_samples=10):
    """
    Plot sample predictions
    
    Args:
        test_generator: Test data generator
        model: Trained model
        class_names: Names of classes
        num_samples: Number of samples to plot
    """
    # Reset generator
    test_generator.reset()
    
    # Get a batch of test data
    x_batch, y_batch = next(test_generator)
    
    # Make predictions
    y_pred = model.predict(x_batch)
    
    # Plot
    plt.figure(figsize=(20, 10))
    for i in range(min(num_samples, len(x_batch))):
        plt.subplot(2, 5, i+1)
        plt.imshow(x_batch[i])
        true_class = np.argmax(y_batch[i])
        pred_class = np.argmax(y_pred[i])
        title_color = 'green' if true_class == pred_class else 'red'
        plt.title(f"True: {class_names[true_class]}\nPred: {class_names[pred_class]}", 
                 color=title_color)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('models/sample_predictions.png')
    plt.close()
    
    print("Sample predictions saved to models/sample_predictions.png")

if __name__ == "__main__":
    # Set memory growth for GPU
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
    
    # Check if model exists
    model_path = 'models/mobilenetv2_model_final.h5'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using train.py")
        exit(1)
    
    # Evaluate model
    evaluate_model(model_path)