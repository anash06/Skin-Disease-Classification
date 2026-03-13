import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, Input, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2, ResNet50

def create_custom_cnn(input_shape=(224, 224, 3), num_classes=7):
    """
    Create a custom CNN model for skin disease classification
    
    Args:
        input_shape: Input image shape
        num_classes: Number of disease classes
        
    Returns:
        Compiled Keras model
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_transfer_learning_model(base_model_name='mobilenetv2', input_shape=(224, 224, 3), num_classes=7):
    """
    Create a transfer learning model using pre-trained networks
    
    Args:
        base_model_name: Name of the base model ('mobilenetv2' or 'resnet50')
        input_shape: Input image shape
        num_classes: Number of disease classes
        
    Returns:
        Compiled Keras model
    """
    # Input layer
    inputs = Input(shape=input_shape)
    
    # Select base model
    if base_model_name.lower() == 'mobilenetv2':
        base_model = MobileNetV2(include_top=False, weights='imagenet', input_tensor=inputs)
    elif base_model_name.lower() == 'resnet50':
        base_model = ResNet50(include_top=False, weights='imagenet', input_tensor=inputs)
    else:
        raise ValueError("Unsupported base model. Choose 'mobilenetv2' or 'resnet50'")
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom layers on top
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=inputs, outputs=outputs)
    
    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def fine_tune_model(model, num_layers_to_unfreeze=10):
    """
    Fine-tune a pre-trained model by unfreezing some layers
    
    Args:
        model: Pre-trained model
        num_layers_to_unfreeze: Number of layers to unfreeze from the end
        
    Returns:
        Fine-tuned model
    """
    # Unfreeze the last num_layers_to_unfreeze layers
    for layer in model.layers[-num_layers_to_unfreeze:]:
        if hasattr(layer, 'trainable'):
            layer.trainable = True
    
    # Recompile with a lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    # Test model creation
    model = create_transfer_learning_model()
    print(model.summary())
    print("Model created successfully!")