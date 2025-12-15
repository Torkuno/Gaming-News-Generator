# Gaming News Generator

This project implements an end-to-end pipeline for generating gaming news articles using fine-tuned generator models. It addresses the challenges of domain-specific content generation while maintaining journalistic standards and ethical considerations.

## Features

- **Dual Implementation Approaches**: Cloud-based fine-tuning with OpenAI GPT-4 API and local fine-tuning with TinyLlama for flexibility and comparison

- **Automated Data Collection**: RSS feed parsing and HTML scraping from 7+ major gaming news outlets

- **Data Preprocessing Pipeline**: Cleaning, formatting, and structuring data for both OpenAI chat format and local JSONL training

- **Model Fine-Tuning**:
  - Cloud: OpenAI API integration with GPT-4.1-nano
  - Local: PyTorch-based training with TinyLlama (1.1B parameters)

- **Interactive Generation Interface**: User prompts, premade templates, and dataset-based generation modes

- **Prompt Engineering**: Advanced techniques for better generation quality and structure enforcement

- **RAG Exploration**: Tested Retrieval-Augmented Generation for factual grounding

- **Comprehensive Quality Evaluation**: Automated metrics for readability, structure, domain terminology, and journalistic standards

## Project Structure

```
./
├── README.md
├── requirements_notebook.txt                   # Notebook dependencies
├── environment.yml                    # Environment for TinyLlama implementation
├── gaming_news_generator.ipynb        # OpenAI method implementation with GPT-4
├── data_collection.py                 # Data pipeline: collect/build dataset (RSS + HTML)
├── llama_finetuned_generator.py       # Train + generate using TinyLlama from HuggingFace
├── data/
│   ├── raw/
│   │   └── gaming_news_raw.json       # Collected raw data
│   └── processed/
│       ├── train.jsonl                # {"text": "..."} per line
│       ├── val.jsonl
│       └── test.jsonl
└── models/
    ├── tinyllama-news/                # Fine-tuned model directory (weights + tokenizer)
    └── outputs/                       # Generated articles (.txt)

```

## Implementation Approaches

This project explores two distinct approaches to fine-tuning language models for gaming news generation: a cloud-based approach using OpenAI's GPT-4 API and a local approach using the TinyLlama model obtained from HuggingFace. Each approach offers unique advantages and trade-offs in terms of cost, control, and performance.

---

## Approach 1: GPT-4 Fine-Tuning (OpenAI API)

### Overview

The first implementation leverages OpenAI's GPT-4.1-nano model through their fine-tuning API. This approach offers a balance between cost-effectiveness and quality, utilizing cloud infrastructure for training and inference. The model is accessed via the OpenAI API, making it suitable for production environments with reliable internet connectivity.

**Key Advantages:**
- Minimal infrastructure requirements
- Proven model architecture with strong baseline performance
- Scalable cloud-based inference
- No local GPU requirements

**Trade-offs:**
- Ongoing API costs for inference
- Less control over model architecture
- Requires internet connectivity
- Data privacy considerations (data sent to OpenAI)

### Prerequisites

- Python 3.8 or higher
- OpenAI API key with sufficient credits
- Internet connection for API access

### Setup

#### 1. Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements_notebook.txt
```

#### 2. Download NLTK Data

The preprocessing pipeline requires NLTK data packages:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

#### 3. Configure OpenAI API Key

Set your OpenAI API key as an environment variable:

**Windows (PowerShell):**
```bash
$env:OPENAI_API_KEY = "your-api-key"
```

**Linux/Mac:**
```bash
export OPENAI_API_KEY="your-api-key"
```

Alternatively, create a `.env` file in the project root:
```
OPENAI_API_KEY=your-api-key
```

### Execution Pipeline

#### Step 1: Collect Data

Scrape gaming news articles from multiple sources using RSS feeds and HTML parsing:

```python
collector = GamingNewsCollector(GAMING_NEWS_SOURCES, CONFIG)
articles = collector.collect_all()
raw_data_file = collector.save_raw_data()
```

The collector aggregates articles from 7+ major gaming outlets and saves them to `data/raw/gaming_news_raw.json`.

#### Step 2: Preprocess Data

Clean and format the collected articles for OpenAI's fine-tuning format:

```python
preprocessor = NewsPreprocessor()
formatted_data = preprocessor.prepare_for_finetuning(articles, format_type='chat')
splits = preprocessor.create_dataset_splits(formatted_data)
```

This step:
- Removes HTML artifacts and special characters
- Structures data in chat format for GPT-4
- Splits data into train/validation/test sets
- Saves processed files to `data/processed/`

#### Step 3: Fine-Tune Model

Upload training data and initiate the fine-tuning job:

```python
fine_tuner = GPTFineTuner(client)
fine_tuner.upload_training_file('data/processed/train.jsonl')
job = fine_tuner.create_fine_tune_job(
    model="gpt-4.1-nano-2025-04-14",
    suffix="gaming-news",
    hyperparameters={"n_epochs": 3}
)
```

Monitor the fine-tuning progress through OpenAI's dashboard or API. Training typically takes several hours depending on dataset size.

**Cost Information (gpt-4.1-nano-2025-04-14):**
- Training: $1.50 per 1M tokens
- Inference Input: $0.20 per 1M tokens
- Inference Output: $0.80 per 1M tokens
- **50% cheaper** than gpt-4o-mini, **81% cheaper** than gpt-3.5-turbo

#### Step 4: Generate Articles

Use the fine-tuned model to generate news articles:

```python
generator = GamingNewsGenerator(client, model_name="your-fine-tuned-model-id")
article = generator.generate_article(
    title="New Game Announcement",
    style="professional",
    outlet="IGN"
)
```

The generator supports:
- Custom article titles
- Multiple writing styles (professional, casual, analytical)
- Outlet-specific formatting
- RAG-enhanced generation for factual grounding

#### Step 5: Evaluate Quality

Assess the generated articles using automated metrics:

```python
evaluator = ArticleEvaluator()
evaluation = evaluator.evaluate_article(article)
```

### Technologies Used (GPT-4 Approach)

| Tool / Library | Purpose |
| --- | --- |
| **OpenAI gpt-4.1-nano** | Cost-effective fine-tuning model |
| **BeautifulSoup4** | Web scraping and HTML parsing |
| **Feedparser** | RSS feed parsing |
| **NLTK** | Natural language processing and text analysis |
| **Pandas/NumPy** | Data manipulation and analysis |
| **Matplotlib/Seaborn** | Data visualization |

### Implementation Files

- `gaming_news_generator.ipynb` - Complete notebook implementation with all workflow steps

---

## Approach 2: TinyLlama Local Fine-Tuning

### Overview

The second implementation uses TinyLlama, a compact 1.1B parameter model from Hugging Face, trained entirely on local hardware. This approach provides complete control over the training process and eliminates ongoing inference costs, making it ideal for research, experimentation, and offline deployment scenarios.

**Key Advantages:**
- Full control over training process and hyperparameters
- No ongoing API costs
- Complete data privacy (no data leaves local machine)
- Suitable for offline/air-gapped environments
- Open-source model with transparent architecture

**Trade-offs:**
- Requires local GPU for efficient training/inference
- Smaller model may have lower baseline performance
- Manual infrastructure management
- Longer generation times compared to cloud APIs

### Prerequisites

- Python 3.10 recommended
- NVIDIA GPU with CUDA support (recommended for training)
- 8GB+ GPU memory for training
- 4GB+ GPU memory for inference

### Setup

#### 1. Create Conda Environment

Set up the isolated environment with all dependencies:

```bash
conda env create -f environment.yml
conda activate advanced-ai-project
```

The environment includes PyTorch, Transformers, and other required libraries optimized for local model training.

#### 2. Collect Data

Run the data collection pipeline to scrape articles via RSS feeds:

```bash
python data_collection.py collect
```

This command:
- Fetches article links from RSS feeds of major gaming outlets
- Extracts full article text via HTML parsing
- Saves raw data to `data/raw/gaming_news_raw.json`

#### 3. Build Fine-Tuning Dataset

Convert raw articles into structured JSONL format for training:

```bash
python data_collection.py build
```

This generates `train.jsonl`, `val.jsonl`, and `test.jsonl` in `data/processed/`. Each line follows the format:

```json
{"text": "### METADATA\n{...}\n### INSTRUCTION\n...\n### ARTICLE\n..."}
```

The format includes:
- **METADATA**: Source, date, outlet information
- **INSTRUCTION**: Generation instructions and style guidelines
- **ARTICLE**: Full article text with proper structure

### Execution Pipeline

#### Step 1: Configure Training Parameters

Edit the hyperparameters at the top of `llama_finetuned_generator.py`:

```python
# Training configuration
num_train_epochs = 3
learning_rate = 2e-4
batch_size = 4
gradient_accumulation_steps = 4
max_seq_length = 1024
```

#### Step 2: Fine-Tune Model

Train the TinyLlama model on your local machine:

```bash
python llama_finetuned_generator.py train
```

This process:
- Loads the base TinyLlama model from Hugging Face
- Applies the training dataset with configured hyperparameters
- Saves checkpoints during training
- Outputs the final model to `models/tinyllama-news/`

Training time varies based on hardware:
- GPU (RTX 3080): ~2-4 hours
- GPU (GTX 1080): ~6-8 hours
- CPU only: Not recommended (days to weeks)

#### Step 3: Generate Articles (Interactive)

Launch the interactive generation interface:

```bash
python llama_finetuned_generator.py generate
```

**Generation Modes:**
1. **User Prompt**: Enter custom prompt/title for article generation
2. **Premade Prompt**: Use predefined template prompt
3. **Dataset Example**: Generate from random title in test set

Generated articles are automatically saved to `models/outputs/` with timestamp-based filenames.

#### Step 4: Evaluate Quality

The evaluation metrics are integrated into the generation pipeline:

```python
evaluator = ArticleEvaluator()
evaluation = evaluator.evaluate_article(article)
```

Evaluation includes readability scores, structure analysis, and domain terminology usage.

### Technologies Used (TinyLlama Approach)

| Tool / Library | Purpose |
| --- | --- |
| **PyTorch** | Training/inference backend |
| **Transformers (Hugging Face)** | Model loading, Trainer API, generation |
| **Datasets (Hugging Face)** | JSONL dataset loading and mapping |
| **Accelerate** | Trainer performance optimization |
| **Feedparser** | RSS feed parsing |
| **Requests** | HTTP fetching |
| **BeautifulSoup4** | HTML parsing and text extraction |

### Output Completeness

To address incomplete generation issues, several measures were implemented:

- **End Marker Enforcement**: Prompts explicitly require `###END` marker
- **Continuation Logic**: Generation continues until end marker or maximum tokens
- **Continuation Nudge**: Prevents model from restarting and enforces structure
- **Token Limit Safeguards**: Maximum generation length to prevent runaway outputs

**Important Note**: Despite these safeguards, factual accuracy is not guaranteed. All generated content should be considered draft material requiring human review and verification.

### Implementation Files

- `llama_finetuned_generator.py` - Complete training and generation pipeline
- `data_collection.py` - Data collection and preprocessing utilities
- `environment.yml` - Conda environment specification

---

## Common Components

The following components are shared across both implementation approaches:

### Gaming News Sources

- IGN
- GameSpot
- Polygon
- Kotaku
- PC Gamer
- Eurogamer
- Rock Paper Shotgun

## Evaluation Metrics

### **Readability**
- Flesch Reading Ease score
- Average sentence/word length
- Sentence and paragraph counts

### **Structure**
- Multi-paragraph formatting
- Proper paragraph balance
- Appropriate first paragraph length

### **Domain Relevance**
- Gaming terminology usage
- Technical accuracy
- Industry-specific language

## Ethical Considerations

The deployment of AI-generated content for news production raises several important ethical considerations that must be carefully addressed. First and foremost, all AI-generated content should always be reviewed by human editors before publication to ensure accuracy, appropriateness, and adherence to journalistic standards. This human oversight serves as a critical safeguard against potential errors, biases, or inappropriate content that the model might generate.

Transparency is another essential consideration in maintaining public trust and ethical journalism practices. News organizations implementing these AI systems should clearly disclose to their readers when content has been AI-generated or -assisted. This transparency preserves customer trust and allows readers to make informed judgments about the content they consume. Without such disclosure, organizations risk eroding public confidence if AI involvement is later discovered or suspected.

To ensure factual accuracy and credibility, this project also tested Retrieval-Augmented Generation, which provides source references for generated content and helps ground the output in real, verifiable information. This approach addresses one of the most significant challenges in AI content generation: the tendency toward hallucinations or fabrication of plausible-sounding but incorrect information. By anchoring generation in retrieved factual sources, the system reduces the risk of spreading misinformation while maintaining the creative and linguistic capabilities of the language model. However, despite these technical safeguards, all generated content should still be treated as draft material that requires verification, fact-checking, and editorial review before publication to uphold the highest standards of journalistic integrity.