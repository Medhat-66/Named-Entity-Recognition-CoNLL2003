import os
import gradio as gr
import torch
from inference import group_entities, predict_entities_transformer
from models.transformer_model import build_transformer_model, build_transformer_tokenizer
from utils.config import CONFIG
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_DIR = os.path.join(CONFIG.checkpoint_dir, 'distilbert_best')
ENTITY_COLORS = {'PER': '#FF6B6B', 'ORG': '#4ECDC4', 'LOC': '#FFD93D', 'MISC': '#A78BFA'}

def load_model():
    tokenizer = build_transformer_tokenizer()
    if os.path.isdir(CHECKPOINT_DIR):
        from transformers import AutoModelForTokenClassification
        model = AutoModelForTokenClassification.from_pretrained(CHECKPOINT_DIR)
    else:
        model = build_transformer_model(CONFIG.num_labels)
    model.to(DEVICE)
    model.eval()
    return (model, tokenizer)
MODEL, TOKENIZER = load_model()

def highlight_entities(text: str) -> str:
    token_label_pairs = predict_entities_transformer(text, MODEL, TOKENIZER, DEVICE)
    entities = group_entities(token_label_pairs)
    if not entities:
        return f'<p>{text}</p><p><i>No entities detected.</i></p>'
    html = f'<p>{text}</p><hr><h4>Detected Entities</h4>'
    for ent in entities:
        color = ENTITY_COLORS.get(ent['type'], '#CCCCCC')
        html += f'<span style="background-color:{color}; padding:4px 8px; border-radius:6px; margin:4px; display:inline-block;"><b>{ent["text"]}</b> — {ent["type"]} (confidence: {ent["confidence"]:.2f})</span> '
    return html

def predict(text: str):
    if not text or not text.strip():
        return '<p><i>Please enter some text.</i></p>'
    return highlight_entities(text)
EXAMPLES = ['Barack Obama was the president of the United States and lived in Washington.', 'Apple Inc. was founded by Steve Jobs in Cupertino, California.', 'The United Nations held a summit in Geneva to discuss climate change.']
with gr.Blocks(title='Named Entity Recognition') as demo:
    gr.Markdown('# 🏷️ Named Entity Recognition (CoNLL-2003)')
    gr.Markdown('Enter free text below to detect **PER** (person), **ORG** (organization), **LOC** (location), and **MISC** entities using a fine-tuned DistilBERT model.')
    with gr.Row():
        input_text = gr.Textbox(label='Input Text', placeholder='Type or paste a sentence...', lines=4)
    submit_btn = gr.Button('Detect Entities', variant='primary')
    output_html = gr.HTML(label='Entities')
    gr.Examples(examples=EXAMPLES, inputs=input_text)
    submit_btn.click(fn=predict, inputs=input_text, outputs=output_html)
    input_text.submit(fn=predict, inputs=input_text, outputs=output_html)
if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=7860, share=False)
