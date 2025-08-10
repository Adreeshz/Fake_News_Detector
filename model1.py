epochs=5

import pandas as pd
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# loading the pre trained tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

# loading the pre trained model for sequence classification
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

# loading the final cleaned dataset
df = pd.read_csv("Final.csv")

# preparing data for the model
text = df['full'].tolist()
labels = df['label'].tolist()

# tokenizing and encoding the data
inputs = tokenizer(text, padding=True, truncation=True, return_tensors='pt')

# creating a tensordataset from the tokenized inputs and labels
dataset = TensorDataset(inputs['input_ids'], inputs['attention_mask'], torch.tensor(labels))

# splitting into training and validation data set
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

batch_size = 16
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# tuning the model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.train()

# using AdamW to optimize
optimizer = AdamW(model.parameters(), lr=2e-5)

epochs = 3
for i in range(epochs):
    for batch in train_dataloader:
        b_input_ids, b_attention_mask, b_labels = [b.to(device) for b in batch]
        model.zero_grad()
        outputs = model(input_ids=b_input_ids, attention_mask=b_attention_mask, labels=b_labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
    print(f"Epoch {i+1} finishes, loss: {loss.item()}")

print("Model tuning complete")

# model evaluation
model.eval()
all_preds = []
all_labels = []
for batch in val_dataloader:
    b_input_ids, b_attention_mask, b_labels = [b.to(device) for b in batch]
    with torch.no_grad():
        outputs = model(input_ids=b_input_ids, attention_mask=b_attention_mask, labels=b_labels)
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=1).flatten()
    all_preds.extend(predictions.cpu().numpy())
    all_labels.extend(b_labels.cpu().numpy())

# calculating the metrics
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='binary')
recall = recall_score(all_labels, all_preds, average='binary')
f1 = f1_score(all_labels, all_preds, average='binary')

print("\nEvaluation Metrics")
print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recalls: {recall}")
print(f"F1 Score: {f1}")

model.save_pretrained('./model')
tokenizer.save_pretrained('./model')