# Inkling 2 Mini benchmark inputs

Each `.txt` file contains whitespace-separated token IDs for the published
Inkling 2 Mini Q8_0 GGUF tokenizer. The first three inputs were generated with
`llama-tokenize -m MODEL -f INPUT --ids` from llama.cpp at
`225a5345bbb0e0c70859af5441ba922beb666fcf`.

| File | Tokens | Source |
|---|---:|---|
| `prose.txt` | 2,000 | The first 2,000 tokens starting at "It is a truth universally acknowledged" in Jane Austen's public-domain *Pride and Prejudice*. [Text edition](https://github.com/GITenberg/Pride-and-Prejudice_1342/blob/master/1342-0.txt) |
| `code.txt` | 2,000 | The first 2,000 tokens of Bucle's own `crates/bucle/src/forward.rs` at `41917fc2d6ca4c920976ec7d13c2d73363947323`. |
| `chat.txt` | 110 | The original repair cafe request in `chat.prompt`. |
| `chat-continuation.txt` | 128 | The IDs fed back during greedy decode by milestone 2's CUDA backend on `chat.txt`. Both engines replay these IDs for throughput runs. |

Keep the original text bytes, including line endings. Use the first 2,000
token IDs for each long prompt. The chat prompt uses the entire tokenizer
output. The continuation contains generated IDs only.
