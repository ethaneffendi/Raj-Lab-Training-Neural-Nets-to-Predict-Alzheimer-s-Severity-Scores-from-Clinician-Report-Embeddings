import numpy as np
from sentence_transformers import SentenceTransformer
from tensorflow.keras.models import load_model

model = load_model('pritamdekaEmbeddingsModel.keras')
embedder = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')

report = '''MR BRAIN WITHOUT CONTRAST:  8/23/2024 12:56 PM
INDICATION (as provided by referring clinician): history of TBI
ADDITIONAL HISTORY: Motor vehicle accident October 25, 2023 with clinical diagnosis of mild, uncomplicated traumatic brain injury; concerns regarding executive function, short-term memory, and language difficulties
COMPARISON: None.
TECHNIQUE: Multiple sequences through the brain were acquired at 3.0 tesla.
MEDICATIONS:
None
FINDINGS:
No acute hemorrhage. No herniation. Mild cerebral volume loss with prominence of the bilateral parietal sulci. No suspicious areas of parenchymal T2 hyperintensity. No reduced diffusion or abnormal susceptibility. No gadolinium given.
Ventricles within normal limits of size for age.  No extra-axial collection.

IMPRESSION: 
No structural abnormality to account for patient's symptoms. 
Report dictated by: Maximilian C Stahl, MD, signed by: Javier Villanueva-Meyer, MD
Department of Radiology and Biomedical Imaging'''
embedding = embedder.encode(report).reshape(1, -1)  
score = model.predict(embedding, verbose=0)
print(score)
