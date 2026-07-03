# FinLlama: Financial Sentiment Classification for Algorithmic Trading Applications

## Overview

FinLlama is a specialized framework for financial sentiment analysis, built on top of the Llama 2 7B model. It leverages the generative power of Large Language Models (LLMs) and enhances them for the specific use case of financial text analysis. By fine-tuning the Llama 2 7B model on a small, supervised dataset of financial sentiment, FinLlama can classify the sentiment of financial news articles while also quantifying the sentiment's strength. This nuanced approach allows traders and portfolio managers to make more informed and precise decisions in algorithmic trading.

This repository provides an implementation of the FinLlama framework using Python and PyTorch, combining state-of-the-art techniques like Low-Rank Adaptation (LoRA) to achieve parameter-efficient fine-tuning. The result is a high-performing model that balances computational efficiency with accuracy, making it suitable for real-world financial applications.

---

## Key Features

1. **Finance-Specific Sentiment Analysis**: 
   - Fine-tuned on financial sentiment datasets to handle the complexities of domain-specific language, lexicon, and context.

2. **Generator-Classifier Architecture**:
   - Combines the generative capabilities of Llama 2 with a classification mechanism to determine both sentiment valence (positive/negative/neutral) and sentiment strength.

3. **Parameter-Efficient Fine-Tuning**:
   - Utilizes **LoRA (Low-Rank Adaptation)** to reduce the number of trainable parameters, minimizing computational overhead and memory usage.

4. **Algorithmic Trading Focus**:
   - Designed to assist in constructing high-return portfolios that are resilient against market volatility and uncertainty.

5. **Open-Source Implementation**:
   - Provides a complete implementation of the FinLlama framework in Python and PyTorch for researchers and practitioners.

---

## Repository Contents

The repository includes the following key components:

1. **Preprocessing Scripts**:
   - Scripts to clean and prepare financial sentiment datasets for fine-tuning.

2. **Model Fine-Tuning**:
   - Implementation of LoRA-based fine-tuning for the Llama 2 7B model using PyTorch.

3. **Sentiment Classification**:
   - Code for using the fine-tuned FinLlama model to classify financial news articles and quantify sentiment strength.

4. **Evaluation**:
   - Scripts to evaluate the model on test datasets and calculate key performance metrics.

5. **Usage Examples**:
   - Ready-to-run Jupyter notebooks demonstrating how to use FinLlama for financial sentiment analysis and decision-making.

---

## Installation

To set up the environment for running FinLlama, follow these steps:

1. Clone the repository:
   ```bash
   git clone https://github.com/your-repository/finllama.git
   cd finllama
   ```

2. Create a virtual environment:
   ```bash
   python -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the Llama 2 model weights:
   - Visit the [Llama 2 Model Page](https://huggingface.co/meta-llama) and follow the instructions to download the 7B model weights. Place the weights in the `models/` directory.

---

## Usage

### 1. Preprocess Data
Prepare your financial sentiment dataset using the provided script:
```bash
python preprocess_data.py --input_file data/raw_data.csv --output_file data/processed_data.json
```

### 2. Fine-Tune FinLlama
Run the fine-tuning script to train the model on your dataset:
```bash
python train.py --data_path data/processed_data.json --output_dir models/finllama --epochs 3 --batch_size 16
```

### 3. Classify Financial Sentiment
Use the fine-tuned FinLlama model to classify new financial news articles:
```bash
python classify.py --model_path models/finllama --input_text "The economy is expected to grow by 3% this quarter."
```

### 4. Evaluate the Model
Evaluate the model's performance on a test dataset:
```bash
python evaluate.py --model_path models/finllama --test_data data/test_data.json
```

---

## Results

According to the research, FinLlama demonstrates strong performance in financial sentiment classification, providing:
- High accuracy in determining sentiment valence (positive, negative, neutral).
- Precise quantification of sentiment strength, offering actionable insights for financial decision-making.
- Improved portfolio management and resilience during volatile market conditions.

---

## How It Works

### Core Concepts

1. **Llama 2 7B Model**:
   - A state-of-the-art Large Language Model with advanced generative capabilities, used as the foundation for FinLlama.

2. **Fine-Tuning with LoRA**:
   - LoRA (Low-Rank Adaptation) is a technique that fine-tunes only a small subset of model parameters, significantly reducing computational and memory costs.

3. **Sentiment Classification**:
   - The model predicts both the sentiment polarity (e.g., positive/negative/neutral) and its intensity, providing a richer perspective for financial decision-making.

---

## Contributing

We welcome contributions to improve FinLlama! If you'd like to contribute:
1. Fork the repository.
2. Create a new branch for your feature or bugfix.
3. Submit a pull request with a detailed description of your changes.

---

## License

This repository is licensed under the MIT License. See the `LICENSE` file for more details.

---

## Citation

If you find this repository useful in your research or work, please consider citing the original paper:

```
@article{finllama2023,
  title={FinLlama: Financial Sentiment Classification for Algorithmic Trading Applications},
  author={Thanos Konstantinidis, Giorgos Iacovides, Mingxue Xu, Tony G. Constantinides, Danilo Mandic},
  journal={arXiv preprint arXiv:2403.12285v1},
  year={2023}
}
```

---

## Acknowledgments

This implementation is based on the research paper *"FinLlama: Financial Sentiment Classification for Algorithmic Trading Applications"* by Thanos Konstantinidis et al. Special thanks to the authors for making their work publicly available.