# Skin Disease Classification Project

This project uses machine learning to classify different skin diseases from images.

## Project Structure
- `data/`: Contains the dataset
- `models/`: Saved model files
- `src/`: Source code
  - `data_preparation.py`: Scripts for data preprocessing
  - `model.py`: Model architecture definition
  - `train.py`: Training script
  - `evaluate.py`: Evaluation script
- `app.py`: Web interface for testing the model

## Setup
1. Install dependencies:
```
pip install -r requirements.txt
```

2. Download the dataset (HAM10000 dataset will be used)

3. Run the training:
```
python src/train.py
```

4. Start the web interface:
```
python app.py
```