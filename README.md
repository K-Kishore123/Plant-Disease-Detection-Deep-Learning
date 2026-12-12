# Plant Disease Detection with Transfer Learning

Image-classification project that trains an EfficientNetB0 transfer-learning model to classify plant leaf images by dataset folder label. Includes dataset preparation, augmentation, training, validation, model export, single-image inference and Streamlit UI.

## Dataset
Use the PlantVillage dataset or another appropriately licensed plant-leaf dataset. Arrange images into class folders:
```
data/plantvillage/
  Apple___healthy/
  Apple___black_rot/
  Tomato___healthy/
  Tomato___Late_blight/
```
The folder names become class labels. Do not commit the image dataset.

## Run
```bash
pip install -r requirements.txt
python -m src.train --data data/plantvillage --epochs 5
python -m src.predict --image path/to/leaf.jpg
streamlit run app.py
```

## Method
- Folder-based image loading and stratified validation split.
- Resize, augmentation and EfficientNetB0 ImageNet feature extraction.
- Classification head training, early stopping and model export.
- Prediction returns the most likely dataset class and confidence.

## Limitations
Image conditions, camera quality, plant variety and dataset distribution affect predictions. This is an educational prototype, not an agronomy diagnosis. Confirm suspected disease with qualified agricultural guidance before treatment.
