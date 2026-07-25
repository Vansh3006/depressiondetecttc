from joblib import load
import warnings
import re

warnings.filterwarnings('ignore')

clean_text = lambda x: [re.sub(r'[^a-zA-Z\s]',  '',re.sub(r'[.,;:]', ' ', text.lower())).strip() for text in x]
model = load('depression_nb_model.joblib')

print(model.predict(clean_text(["I am feeling a little bit depressed with how things are going on."])))

