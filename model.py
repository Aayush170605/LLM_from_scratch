import tensorflow as tf
from tensorflow.keras import layers, Model

class CausalSelfAttention(layers.Layer):
    """ Vanilla multi-head masked self-attention layer with a causal mask """
    def __init__(self, n_embd, n_head, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.n_head = n_head
        self.n_embd = n_embd
        self.mha = layers.MultiHeadAttention(num_heads=n_head, key_dim=n_embd // n_head)
        self.drop = layers.Dropout(dropout_rate)
        
    def call(self, x, training=False):
        seq_len = tf.shape(x)[1]
        # Lower-triangular causal matrix mask
        mask = tf.linalg.band_part(tf.ones((seq_len, seq_len), dtype=tf.bool), -1, 0)
        mask = tf.reshape(mask, (1, seq_len, seq_len))
        
        attn_output = self.mha(query=x, value=x, key=x, attention_mask=mask, training=training)
        return self.drop(attn_output, training=training)

class FeedForward(layers.Layer):
    """ 4x expansion hidden layer with GELU activation """
    def __init__(self, n_embd, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.net = tf.keras.Sequential([
            layers.Dense(4 * n_embd, activation='gelu'),
            layers.Dense(n_embd),
            layers.Dropout(dropout_rate)
        ])
        
    def call(self, x, training=False):
        return self.net(x, training=training)

class Block(layers.Layer):
    """ Transformer Decoder block with Pre-Layer Normalization """
    def __init__(self, n_embd, n_head, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.ln1 = layers.LayerNormalization(epsilon=1e-5)
        self.sa = CausalSelfAttention(n_embd, n_head, dropout_rate)
        self.ln2 = layers.LayerNormalization(epsilon=1e-5)
        self.ffwd = FeedForward(n_embd, dropout_rate)
        
    def call(self, x, training=False):
        x = x + self.sa(self.ln1(x), training=training)
        x = x + self.ffwd(self.ln2(x), training=training)
        return x

class GPTLanguageModel(Model):
    """ Decoder-only Generative Pre-trained Transformer """
    def __init__(self, vocab_size, n_embd=384, block_size=256, n_layer=6, n_head=6, dropout_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.block_size = block_size
        self.token_embedding_table = layers.Embedding(vocab_size, n_embd)
        self.position_embedding_table = layers.Embedding(block_size, n_embd)
        self.blocks = [Block(n_embd, n_head, dropout_rate) for _ in range(n_layer)]
        self.ln_f = layers.LayerNormalization(epsilon=1e-5)
        self.lm_head = layers.Dense(vocab_size)
        
    def call(self, idx, training=False):
        b, t = tf.shape(idx)[0], tf.shape(idx)[1]
        tok_emb = self.token_embedding_table(idx)
        pos = tf.range(0, t, dtype=tf.int32)
        pos_emb = self.position_embedding_table(pos)
        
        x = tok_emb + pos_emb
        for block in self.blocks:
            x = block(x, training=training)
            
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def generate(self, idx, max_new_tokens, temperature=0.7):
        """ Autoregressive inference generation loop """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond, training=False)
            logits = logits[:, -1, :] 
            logits = logits / max(temperature, 1e-5)
            next_token = tf.random.categorical(logits, num_samples=1, dtype=tf.int32)
            idx = tf.concat([idx, next_token], axis=1)
        return idx