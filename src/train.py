import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

from data_preparation import create_data_generators
from model import create_transfer_learning_model, fine_tune_model

def train_model(epochs=20, batch_size=32, model_type='mobilenetv2'):
    """
    Train the skin disease classification model
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
        model_type: Type of model to use ('custom', 'mobilenetv2', 'resnet50')
    
    Returns:
        Trained model and training history
    """
    # Create data generators
    train_generator, val_generator, _ = create_data_generators(batch_size)
    
    # Get number of classes
    num_classes = len(train_generator.class_indices)
    print(f"Training model for {num_classes} classes: {list(train_generator.class_indices.keys())}")
    
    # Create model directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Create model
    if model_type == 'custom':
        model = create_custom_cnn(num_classes=num_classes)
        model_path = 'models/custom_cnn_model.h5'
    else:
        model = create_transfer_learning_model(base_model_name=model_type, num_classes=num_classes)
        model_path = f'models/{model_type}_model.h5'
    
    # Define callbacks
    callbacks = [
        ModelCheckpoint(
            model_path, 
            monitor='val_accuracy', 
            verbose=1, 
            save_best_only=True, 
            mode='max'
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6
        )
    ]
    
    # Train the model
    print(f"Starting training for {epochs} epochs...")
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks
    )
    
    # Fine-tune the model if using transfer learning
    if model_type != 'custom':
        print("Fine-tuning the model...")
        model = fine_tune_model(model)
        
        # Continue training with fine-tuning
        fine_tune_history = model.fit(
            train_generator,
            epochs=10,
            validation_data=val_generator,
            callbacks=callbacks
        )
        
        # Combine histories
        for key in history.history:
            history.history[key].extend(fine_tune_history.history[key])
    
    # Save the final model
    model.save(model_path.replace('.h5', '_final.h5'))
    print(f"Model saved to {model_path.replace('.h5', '_final.h5')}")
    
    # Plot training history
    plot_training_history(history)
    
    return model, history

def plot_training_history(history):
    """
    Plot training and validation accuracy/loss
    
    Args:
        history: Training history
    """
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig('models/training_history.png')
    plt.close()
    
    print("Training history plot saved to models/training_history.png")

if __name__ == "__main__":
    # Set memory growth for GPU
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        print("GPU memory growth enabled")
    
    # Train model
    model, history = train_model(epochs=5, batch_size=32, model_type='mobilenetv2')
    print("Training completed successfully!")