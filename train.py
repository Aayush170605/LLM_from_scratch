import os
import numpy as np
import tensorflow as tf
from model import GPTLanguageModel

# =====================================================================
# HYPERPARAMETERS (Optimized for MacBook Air M2 Performance)
# =====================================================================
batch_size = 16          # Number of independent sequences processed in parallel
block_size = 256         # Context length window
max_iters = 5000         # Total training steps
eval_interval = 500      # Check validation loss every X steps
learning_rate = 3e-4     # AdamW Optimizer step size
eval_iters = 200         # Iterations used to average evaluation loss
n_embd = 384             # Vector embedding dimensions
n_head = 6               # 384 // 6 = 64 dimensions per attention head
n_layer = 6              # Number of sequential transformer layers
dropout_rate = 0.2       # Regularization dropout probability
vocab_size = 50257       # Tiktoken GPT-2 vocabulary capacity

data_dir = os.path.join(os.path.dirname(__file__), 'data')

# High-Speed Data Streaming via memory mapping
def get_batch(split):
    filename = os.path.join(data_dir, f'{split}.bin')
    data = np.memmap(filename, dtype=np.uint16, mode='r')
    
    # Pick random entry offsets inside the flat array
    ix = tf.random.uniform(shape=(batch_size,), minval=0, maxval=len(data) - block_size, dtype=tf.int32).numpy()
    
    x = np.stack([data[i:i+block_size] for i in ix])
    y = np.stack([data[i+1:i+block_size+1] for i in ix])
    
    return tf.convert_to_tensor(x, dtype=tf.int32), tf.convert_to_tensor(y, dtype=tf.int32)

@tf.function(reduce_retracing=True)
def run_eval_step(model, x, y):
    logits = model(x, training=False)
    logits = tf.reshape(logits, (-1, tf.shape(logits)[-1]))
    targets = tf.reshape(y, (-1,))
    loss = tf.keras.losses.sparse_categorical_crossentropy(targets, logits, from_logits=True)
    return tf.reduce_mean(loss)

def estimate_loss(model):
    out = {}
    for split in ['train', 'val']:
        losses = []
        for _ in range(eval_iters):
            X, Y = get_batch(split)
            loss = run_eval_step(model, X, Y)
            losses.append(loss.numpy())
        out[split] = np.mean(losses)
    return out

def main():
    print("Initializing GPT Language Model...")
    model = GPTLanguageModel(
        vocab_size=vocab_size, n_embd=n_embd, block_size=block_size, 
        n_layer=n_layer, n_head=n_head, dropout_rate=dropout_rate
    )
    
    # Run a single batch pass to construct internal Keras weights
    dummy_x = tf.zeros((batch_size, block_size), dtype=tf.int32)
    _ = model(dummy_x)
    
    optimizer = tf.keras.optimizers.AdamW(learning_rate=learning_rate)
    print("Model compilation complete. Accelerated optimization starting...")
    
    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            logits = tf.reshape(logits, (-1, tf.shape(logits)[-1]))
            targets = tf.reshape(y, (-1,))
            loss = tf.keras.losses.sparse_categorical_crossentropy(targets, logits, from_logits=True)
            mean_loss = tf.reduce_mean(loss)
            
        gradients = tape.gradient(mean_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return mean_loss

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)
            print(f"Step {step:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}")
            model.save_weights('model_weights.weights.h5')
            print("--> Checkpoint saved successfully.")
            
        xb, yb = get_batch('train')
        loss = train_step(xb, yb)
        
        if step % 50 == 0:
            print(f"Step {step:4d} | Batch Train Loss: {loss.numpy():.4f}")

if __name__ == '__main__':
    main()