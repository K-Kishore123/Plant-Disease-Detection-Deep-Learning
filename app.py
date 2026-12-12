"""Streamlit image upload interface for plant-leaf classification."""
import tempfile,os,streamlit as st
from src.predict import predict
st.set_page_config(page_title="Plant Disease Detection",page_icon="🌿")
st.title("Plant Disease Detection")
st.write("Upload a plant leaf image to classify it using the trained model.")
file=st.file_uploader("Leaf image",type=["jpg","jpeg","png"])
if file:
 st.image(file,caption="Uploaded leaf",use_container_width=True)
 if st.button("Classify image"):
  path=None
  try:
   suffix=os.path.splitext(file.name)[1] or ".jpg"
   with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp:
    tmp.write(file.getvalue()); path=tmp.name
   result=predict(path); st.metric("Predicted dataset class",result["label"]); st.metric("Model confidence",f"{result['confidence']:.1%}")
   st.warning("This is an educational model output, not a confirmed plant disease diagnosis.")
  except Exception as e: st.error(str(e))
  finally:
   if path and os.path.exists(path): os.remove(path)
