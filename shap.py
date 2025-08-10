import pandas as pd
import torch
import shap
from transformers import DistilBertTokenizer,DistilBertForSequenceClassification
import numpy as np

#load and save the model and tokenizer

tokenizer=DistilBertTokenizer.from_pretrained('./model')
model=DistilBertForSequenceClassification.from_pretrained('./model')

#setting the model to evaluation mode

model.eval()
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

#loading the cleaned data for shap
df=pd.read_csv('Final.csv')

sample_df=df.sample(n=40, random_state=42).reset_index(drop=True)

text_sample= sample_df['full'].tolist()
labels_sample=sample_df['label'].tolist()

# Define a function that gets the model's predictions (logits)
def f(x):
    # Tokenize the input list of strings
    encoded_input = tokenizer(x.tolist(), padding=True, truncation=True, return_tensors='pt')
    encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
    
    with torch.no_grad():
        outputs = model(**encoded_input)
    
    # Return the logits for the 'true' class (index 1)
    return outputs.logits[:, 1].cpu().numpy()

# Initialize the SHAP explainer
explainer = shap.Explainer(f, tokenizer)


print("Calculating SHAP values (this may take a few minutes)...")
shap_values = explainer(text_sample)
print("SHAP values calculated.")

# Generate a Summary Plot to see the most important words overall
print("Generating Summary Plot...")
shap.plots.bar(shap_values.abs.mean(0))

# Generate a Force Plot for a single example
print("\nGenerating Force Plot for a sample article...")
example_index = 0  # You can change this index to see different examples
shap.plots.force(shap_values[example_index])


