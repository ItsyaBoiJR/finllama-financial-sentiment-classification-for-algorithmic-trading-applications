import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaForCausalLM, LlamaTokenizer
from peft import get_peft_model, LoraConfig, TaskType
import numpy as np

# Define a simple dataset for financial sentiment classification
class FinancialSentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float),
        }

# Define the sentiment classification head
class SentimentClassifier(nn.Module):
    def __init__(self, hidden_size):
        super(SentimentClassifier, self).__init__()
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, hidden_states):
        # Use the hidden state of the last token (CLS token)
        cls_hidden_state = hidden_states[:, -1, :]
        logits = self.fc(cls_hidden_state)
        return self.sigmoid(logits)

# Define the FinLlama model
class FinLlama(nn.Module):
    def __init__(self, model_name, lora_r=8, lora_alpha=16, lora_dropout=0.1):
        super(FinLlama, self).__init__()
        self.base_model = LlamaForCausalLM.from_pretrained(model_name)
        self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
        
        # Apply LoRA for parameter-efficient fine-tuning
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"]
        )
        self.base_model = get_peft_model(self.base_model, lora_config)
        
        # Add sentiment classification head
        self.classifier = SentimentClassifier(self.base_model.config.hidden_size)

    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states[-1]
        sentiment_scores = self.classifier(hidden_states)
        return sentiment_scores

# Training function
def train_model(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs.squeeze(), labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)

# Evaluation function
def evaluate_model(model, dataloader, device):
    model.eval()
    predictions, true_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids, attention_mask)
            predictions.extend(outputs.squeeze().cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    return predictions, true_labels

if __name__ == "__main__":
    # Dummy data
    texts = [
        "The company's stock price surged after the announcement of record profits.",
        "The market is expected to crash due to poor economic data.",
        "Investors are optimistic about the new product launch.",
        "The recent scandal has negatively impacted the company's reputation.",
    ]
    labels = [1, 0, 1, 0]  # 1: Positive sentiment, 0: Negative sentiment

    # Hyperparameters
    model_name = "meta-llama/Llama-2-7b-hf"
    batch_size = 2
    learning_rate = 1e-4
    num_epochs = 3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer and dataset
    tokenizer = LlamaTokenizer.from_pretrained(model_name)
    dataset = FinancialSentimentDataset(texts, labels, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model, optimizer, and loss function
    model = FinLlama(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCELoss()

    # Training loop
    for epoch in range(num_epochs):
        train_loss = train_model(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {train_loss:.4f}")

    # Evaluation
    predictions, true_labels = evaluate_model(model, dataloader, device)
    print("Predictions:", predictions)
    print("True Labels:", true_labels)