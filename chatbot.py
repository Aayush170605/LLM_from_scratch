import os
import tensorflow as tf
import tiktoken
from model import GPTLanguageModel

block_size = 256
n_embd = 384
n_head = 6
n_layer = 6
vocab_size = 50257
weights_path = 'model_weights.weights.h5'

print("Loading Tiktoken tokenizer (gpt2)...")
enc = tiktoken.get_encoding("gpt2")

model = GPTLanguageModel(vocab_size=vocab_size, n_embd=n_embd, block_size=block_size, n_layer=n_layer, n_head=n_head)
_ = model(tf.zeros((1, 1), dtype=tf.int32)) # Build structure

if os.path.exists(weights_path):
    print(f"Loading weights from '{weights_path}'...")
    model.load_weights(weights_path)
else:
    print("\n[Warning] No trained weights found! Output will be random gibberish.")

print("\n" + "="*50 + "\n  GPT Chatbot Activated! Type 'exit' to quit.\n" + "="*50 + "\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    if not user_input.strip():
        continue
        
    context = tf.convert_to_tensor([enc.encode_ordinary(user_input)], dtype=tf.int32)
    print("\nAI is generating...", end="\r")
    
    # Call the inference generation loop from model.py
    output_tokens = model.generate(context, max_new_tokens=100, temperature=0.7)
    
    # Strip away your input tokens to only print out what the model generated
    new_tokens = output_tokens[0, tf.shape(context)[1]:].numpy().tolist()
    print(f"AI: {enc.decode(new_tokens)}\n")