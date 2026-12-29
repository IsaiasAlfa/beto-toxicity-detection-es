# Fine-Tuning BETO for Toxicity Detection in Spanish

Binary toxicity classifier (toxic/non-toxic) for Spanish text, built through supervised fine-tuning (SFT) of the BETO model on the ES Benchmark Binary dataset.

## Description

This project fine-tunes [BETO](https://github.com/dccuchile/beto) (`dccuchile/bert-base-spanish-wwm-uncased`), a BERT model pre-trained on Spanish text, to classify Spanish texts as toxic or non-toxic. Training uses the [ES Benchmark Binary](https://huggingface.co/datasets/mrinaldi/es_benchmark_binary) dataset, a Spanish binary classification benchmark with 67,924 examples derived from IberLEF Toxicity Detection 2021.

Toxicity detection is a high-impact task in content moderation, social networks and digital platforms, with direct implications for debates on freedom of expression and online safety.

## Tech stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| DL framework | PyTorch 2.12 + CUDA 13.0 |
| Models and tokenizers | HuggingFace Transformers 5.12.1 |
| Dataset loading | HuggingFace Datasets 5.0.0 |
| Metrics | scikit-learn 1.9.0 |
| Hardware | NVIDIA GeForce RTX 5070 |
| Operating system | Fedora Linux |

## Model

**Base:** `dccuchile/bert-base-spanish-wwm-uncased` (BETO)

BETO is a BERT model trained on the Spanish Wikipedia corpus with Whole Word Masking. A linear classification layer (`Linear(768 → 2)`) is added on top of it, which uses the embedding of the `[CLS]` token to produce the binary prediction.

```
Text → BETO tokenizer → BETO (12 Transformer layers) → [CLS] embedding → Linear(768→2) → {Toxic, Non-toxic}
```

## Dataset

**ES Benchmark Binary** (`mrinaldi/es_benchmark_binary`): Spanish binary classification benchmark with 67,924 examples derived from IberLEF Toxicity Detection 2021.

| Label | Class | Examples |
|---|---|---|
| 0 | Non-toxic | 43,663 |
| 1 | Toxic | 24,261 |

> **Note:** the dataset has a class imbalance of approximately 2:1 (non-toxic vs. toxic), which can bias predictions toward the majority class.

## Hyperparameters

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Max tokens | 128 |
| Train/Val split | 90% / 10% |
| Optimizer | AdamW |
| Loss function | CrossEntropyLoss |

## Pipeline

1. GPU detection and environment setup
2. Loading of the ES Benchmark Binary dataset (train/validation)
3. Tokenization with the BETO tokenizer (truncation + padding to 128 tokens)
4. Loading of BETO with a binary classification layer
5. Hyperparameter definition
6. Training loop on GPU with evaluation per epoch
7. Saving of the fine-tuned model

## Results

| Epoch | Loss | Accuracy | F1 |
|---|---|---|---|
| 1 | 0.3706 | 87.19% | 85.25% |
| 2 | 0.1998 | 90.76% | 89.89% |
| 3 | 0.0937 | 92.07% | 91.26% |

## Limitations

### Domain bias
The model was trained exclusively on political tweets in Spanish from Spain (IberLEF 2021), so its predictions are only reliable within that specific domain. Evaluating it on texts from other domains shows severe degradation:

- **Direct insults** (`"Eres un idiota"`, `"Ojalá te mueras"`; "you're an idiot", "I hope you die") → incorrectly classified as **non-toxic**
- **Praise and neutral texts** (`"Me encanta este producto"`, `"Eres un genio"`; "I love this product", "you're a genius") → incorrectly classified as **toxic**

### Sarcasm as the dominant signal
The dataset contains a high proportion of political sarcasm structured as false praise. The model learned to associate certain positive grammatical structures with toxicity, which produces false positives on genuinely positive texts.

### Future work
- Retrain with a dataset of explicit toxicity and clearer annotation criteria
- Apply class balancing techniques (oversampling, class weights) to correct the 2:1 imbalance

## Installation

```bash
# Clone the repository
git clone https://github.com/IsaiasAlfa/beto-toxicity-detection-es.git
cd beto-toxicity-detection-es

# Create a virtual environment with Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** a GPU with CUDA support is required. The project was developed with CUDA 13.0 and PyTorch 2.12.

## Usage

```bash
# Training
python main.py

# Prediction
python predict.py
```

## Project structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── predict.py
└── src/
    ├── __init__.py
    ├── config.py
    ├── dataset.py
    ├── model.py
    ├── train.py
    └── evaluate.py
```

## References

- [BETO: Spanish BERT](https://github.com/dccuchile/beto), Cañete et al., 2020
- [ES Benchmark Binary](https://huggingface.co/datasets/mrinaldi/es_benchmark_binary), mrinaldi, 2025
- [IberLEF Toxicity Detection 2021](https://competitions.codalab.org/competitions/28679)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)

## Author

**Isaías Alberto Alfaro Ugalde** ([@IsaiasAlfa](https://github.com/IsaiasAlfa))
