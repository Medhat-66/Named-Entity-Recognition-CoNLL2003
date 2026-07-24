from transformers import AutoModelForTokenClassification, AutoTokenizer
from utils.config import CONFIG

def build_transformer_model(num_labels: int, model_name: str=CONFIG.transformer_model_name):
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels, id2label=CONFIG.id2label, label2id=CONFIG.label2id)
    return model

def build_transformer_tokenizer(model_name: str=CONFIG.transformer_model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    return tokenizer
