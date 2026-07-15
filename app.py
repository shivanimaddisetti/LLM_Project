import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


model = AutoModelForCausalLM.from_pretrained(
    model_name
)
import pandas as pd

qa_data = [
    ("How can I check my train status?", "You can check your train status using the train number on the railway website or mobile app."),
    ("How do I book a train ticket?", "You can book train tickets through the official railway booking portal or authorized apps."),
    ("How can I cancel my train ticket?", "Log in to your booking account, select the ticket, and choose the cancel option."),
    ("What is PNR?", "PNR stands for Passenger Name Record and is used to track your ticket booking status."),
    ("How do I check my PNR status?", "Enter your 10-digit PNR number on the railway website or app."),
    ("What is RAC?", "RAC stands for Reservation Against Cancellation, allowing partial seat confirmation."),
    ("What is a waitlisted ticket?", "A waitlisted ticket is not confirmed until seats become available."),
    ("How can I check seat availability?", "Use the train search feature and select your travel date."),
    ("How do I know the platform number?", "Platform numbers are displayed at stations and on railway apps before departure."),
    ("Can I change my boarding station?", "Yes, you can change your boarding station before the permitted time."),
]

# Generate 100 Q&A pairs
questions = []
for i in range(100):
    q, a = qa_data[i % len(qa_data)]
    questions.append({
        "Question_ID": i + 1,
        "Question": q,
        "Answer": a
    })

df = pd.DataFrame(questions)

print(df)

# Save files
df.to_csv("railway_information_qa.csv", index=False)
df.to_excel("railway_information_qa.xlsx", index=False)

print("Dataset saved successfully.")
from datasets import load_dataset
df.to_json("train_data.json", orient="records",indent=4)
dataset = load_dataset("json", data_files="train_data.json")
print(dataset)
def formatting(data):
  return{
      "text":f"""###Question: {data["Question"]}
                ###Answer: {data["Answer"]}"""
  }
dataset=dataset["train"].map(formatting)
print(dataset)
tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt["text"],padding="max_length",truncation=True,max_length=128)
  result["labels"] = result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)
from peft import (LoraConfig,get_peft_model)
config=LoraConfig(r=8,lora_alpha=16,
                    target_modules=["q_proj","v_proj"],
                  lora_dropout=0.1,bias="none",task_type="CAUSAL_LM")
model=get_peft_model(model,config)
model.print_trainable_parameters()
data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,mlm=False,
)
training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=True
)
trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()
import torch

# Get the device where the model is loaded
device = next(model.parameters()).device

# Prompt
prompt = """### Question:
How can I check my train status?

### Answer:
"""

# Tokenize the input
inputs = tokenizer(prompt, return_tensors="pt")

# Move inputs to the same device as the model
inputs = {k: v.to(device) for k, v in inputs.items()}

# Generate response
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=300)

# Decode and print the output
print(tokenizer.decode(output[0], skip_special_tokens=True))
