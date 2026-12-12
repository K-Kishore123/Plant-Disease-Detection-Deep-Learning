"""Train an EfficientNetB0 transfer-learning classifier on folder-labelled leaf images."""
import argparse,json
from pathlib import Path
import tensorflow as tf

def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/plantvillage"); p.add_argument("--epochs",type=int,default=5); p.add_argument("--size",type=int,default=224); p.add_argument("--batch-size",type=int,default=32); a=p.parse_args()
 root=Path(a.data)
 if not root.exists(): raise SystemExit(f"Dataset directory not found: {root}")
 train=tf.keras.utils.image_dataset_from_directory(root,validation_split=.2,subset="training",seed=42,image_size=(a.size,a.size),batch_size=a.batch_size)
 val=tf.keras.utils.image_dataset_from_directory(root,validation_split=.2,subset="validation",seed=42,image_size=(a.size,a.size),batch_size=a.batch_size)
 classes=train.class_names
 if len(classes)<2: raise SystemExit("At least two class folders are required.")
 autotune=tf.data.AUTOTUNE
 aug=tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"),tf.keras.layers.RandomRotation(.08),tf.keras.layers.RandomZoom(.1)])
 base=tf.keras.applications.EfficientNetB0(include_top=False,weights="imagenet",input_shape=(a.size,a.size,3))
 base.trainable=False
 inputs=tf.keras.Input((a.size,a.size,3)); x=aug(inputs); x=tf.keras.applications.efficientnet.preprocess_input(x)
 x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dropout(.25)(x); outputs=tf.keras.layers.Dense(len(classes),activation="softmax")(x)
 model=tf.keras.Model(inputs,outputs); model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
 model.fit(train.prefetch(autotune),validation_data=val.prefetch(autotune),epochs=a.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)])
 out=Path("models"); out.mkdir(exist_ok=True); model.save(out/"plant_disease_efficientnet.keras")
 (out/"classes.json").write_text(json.dumps(classes,indent=2),encoding="utf-8")
 (out/"image_size.json").write_text(json.dumps({"size":a.size}),encoding="utf-8")
 print("Saved model and labels. Validation metrics above are from this dataset split.")
if __name__=="__main__": main()
