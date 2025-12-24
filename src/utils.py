import pandas as pd
import joblib

def load_model(model_path):
    return joblib.load(model_path)

def load_encoders(enc_path):
    return joblib.load(enc_path)
