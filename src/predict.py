"""Predict the dataset label for a single leaf image."""
import argparse,json
import numpy as np,tensorflow as tf
def predict(image_path):
 size=json.load(open("models/image_size.json",encoding="utf-8"))["size"]
 classes=json.load(open("models/classes.json",encoding="utf-8"))
 image=tf.keras.utils.load_img(image_path,target_size=(size,size))
 x=tf.keras.utils.img_to_array(image)[None,...]
 model=tf.keras.models.load_model("models/plant_disease_efficientnet.keras")
 probs=model.predict(x,verbose=0)[0]; idx=int(np.argmax(probs))
 return {"label":classes[idx],"confidence":float(probs[idx])}
def main():
 p=argparse.ArgumentParser(); p.add_argument("--image",required=True); a=p.parse_args()
 print(json.dumps(predict(a.image),indent=2))
 print("Educational prediction only; confirm with an agricultural expert.")
if __name__=="__main__": main()
