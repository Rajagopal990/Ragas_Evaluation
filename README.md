# Grounded Prompting with RAGAS

A demonstration of a grounded Retrieval-Augmented Generation (RAG) pipeline for customer support questions. The project retrieves context from a local Chroma vector database and uses Ollama-hosted language models to generate and evaluate answers.

The notebook evaluates answers with RAGAS metrics:

- Faithfulness
- Answer relevancy
- Context precision
- Context recall
- Answer correctness

## Project Structure

- `Grounded_prompting_with_RAGAS.ipynb` — end-to-end RAG and RAGAS evaluation notebook
- `customer_support_ragas_results.csv` — generated evaluation results (created after a successful run)

## How It Works

1. Customer support policy statements are loaded as LangChain documents.
2. `nomic-embed-text` converts the documents into embeddings.
3. Chroma stores embeddings and retrieves relevant context.
4. A grounded prompt asks Qwen 2.5:3B to answer each question using only the retrieved context.
5. RAGAS evaluates the generated answers, contexts, and ground-truth answers.
6. Individual and average metric scores are printed and saved to CSV.

## Requirements

- Python 3.10 or newer
- Jupyter Notebook or JupyterLab
- Ollama
- Internet access for installing Python packages and pulling Ollama models
- At least 8 GB RAM is recommended

## Setup

### 1. Install Ollama

Install Ollama for your operating system from:

https://ollama.com

Verify the installation:

```bash
ollama --version
```

### 2. Pull the required models

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Then confirm that both models are available:

```bash
ollama list
```

Start Ollama if it is not already running:

```bash
ollama serve
```

### 3. Install Python dependencies

Create a virtual environment and install the packages used by the notebook:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install langchain-chroma langchain-ollama langchain-core ragas datasets pandas jupyter
```

### 4. Run the notebook

```bash
jupyter notebook
```

Open `Grounded_prompting_with_RAGAS.ipynb`, then run all cells.

## Sample Questions

The notebook asks grounded questions such as:

- What is the refund policy for damaged products?
- How long does a refund take after approval?
- When can customers cancel their orders?

The LLM is instructed not to use outside knowledge and to respond with `Information not found in the documents` when the required information is unavailable.

## Evaluation Output

After evaluation, the notebook prints:

- Scores for each question and metric
- Average scores for all metrics
- A completion message with the CSV output location

The results file is written to:

```text
customer_support_ragas_results.csv
```

## Configuration

The main settings are defined near the beginning of the notebook:

```python
OLLAMA_URL = "http://localhost:11434"
GENERATION_MODEL = "qwen2.5:3b"
EVALUATION_MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text"
```

You can change these values if you have downloaded a different Ollama model.

## Troubleshooting

### Ollama is not running

Run:

```bash
ollama serve
```

Then open `http://localhost:11434/api/tags` and confirm that the API is reachable.

### A model is missing

Pull it with Ollama:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### Notebook setup commands fail on Windows

The first notebook cell contains Linux-style commands such as `apt-get` and `nohup`. Those commands are intended for a Linux or Colab environment. On Windows, install Ollama and the required models using the setup instructions above, skip the system-installation cell, and run the remaining Python cells.

### RAGAS evaluation fails

- Confirm that Ollama is running.
- Confirm that `qwen2.5:3b` and `nomic-embed-text` are installed.
- Increase `timeout` or reduce `max_workers` if evaluation is slow.
- Keep `raise_exceptions=True` while debugging so errors are not hidden.

## License

Add your preferred open-source license here.
