from pathlib import Path
def test_training_and_prediction_modules_exist():
 assert Path("src/train.py").exists()
 assert Path("src/predict.py").exists()
