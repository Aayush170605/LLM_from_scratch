import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

# MacBook Air M2 has 8 CPU cores. We will use all 8 for fast parallel tokenization.
NUM_PROC = 8

def main():
    # 1. Setup paths to match your project blueprint
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    # 2. Initialize OpenAI's tiktoken BPE Tokenizer (GPT-2 standard, vocab size: 50,257)
    # Using BPE instead of a character-level tokenizer is mandatory for a "real" LLM.
    print("Initializing tiktoken BPE tokenizer (gpt2)...")
    enc = tiktoken.get_encoding("gpt2")
    
    # 3. Load the full OpenWebText dataset (roughly 41 GB uncompressed text)
    print("Connecting to Hugging Face to load OpenWebText (this may take a moment to initialize)...")
    dataset = load_dataset("skylion007/openwebtext", num_proc=NUM_PROC)

    # 4. Partition dataset into Train (99%) and Validation (1%)
    # 1% of OpenWebText provides roughly ~9 million tokens, which is an excellent baseline for validation.
    print("Splitting dataset into train and validation sets...")
    split_dataset = dataset["train"].train_test_split(test_size=0.01, seed=1337, shuffle=True)
    split_dataset['val'] = split_dataset.pop('test') # Rename 'test' back to 'val'

    # 5. Define tokenization tracking function
    def process(example):
        # encode_ordinary is faster as it skips parsing specific special regex sequences
        ids = enc.encode_ordinary(example['text'])
        ids.append(enc.eot_token) # Append <|endoftext|> marker to separate articles
        return {'ids': ids, 'len': len(ids)}

    print(f"Beginning multi-threaded tokenization across {NUM_PROC} CPU cores...")
    tokenized = split_dataset.map(
        process,
        remove_columns=['text'],
        desc="Tokenizing text corpus",
        num_proc=NUM_PROC,
    )

    # 6. Stream token shards directly into compressed flat binary arrays on your SSD
    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.int64)
        filename = os.path.join(data_dir, f'{split}.bin')
        
        # Performance Win: GPT-2's maximum token ID is 50,256. 
        # Using np.uint16 (0-65535) cuts your file sizes exactly in HALF compared to standard int32/int64!
        dtype = np.uint16 
        
        print(f"Allocating memory-map file for {split}: {filename} (Total tokens: {arr_len:,})...")
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        
        # Break dataset into 1024 virtual shards to safely stream/flush to disk without a RAM spike
        total_batches = 1024
        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f"Writing {split}.bin to disk"):
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True)
            if len(batch) == 0:
                continue
            chunk = np.concatenate(batch['ids'])
            arr[idx:idx + len(chunk)] = chunk
            idx += len(chunk)
            
        arr.flush()
        print(f"Successfully finalized and cached {filename}!")

if __name__ == '__main__':
    main()