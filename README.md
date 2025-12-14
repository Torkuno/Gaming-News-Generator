# Gaming News Generator

This project implements an end-to-end pipeline for generating gaming news articles using fine-tuned generator models. It addresses the challenges of domain-specific content generation while maintaining journalistic standards and ethical considerations.

## Features

- **Data Collection**: Automated scraping from 7+ major gaming news outlets

- **Data Preprocessing**: Cleaning and formatting for model fine-tuning

- **Model Fine-Tuning**: OpenAI API integration for custom model training

- **Prompt Engineering**: Advanced techniques for better generation quality

- **RAG Implementation**: Retrieval-Augmented Generation for factual accuracy

- **Quality Evaluation**: Automated metrics for readability, structure, and terminology

## Project Structure

```
./
├── README.md
├── environment.yml
├── data_collection.py                 # Data pipeline: collect/build dataset (RSS + HTML)
├── llama_finetuned_generator.py       # Train + generate using Hugging Face (TinyLlama)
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

## Setup

### Prerequisites

- Python 3.10 recommended
- Optional: NVIDIA GPU + CUDA for training/inference acceleration

### Installation

#### 1. Install dependencies

Create the conda environment

```bash
conda env create -f environment.yml
conda activate advanced-ai-project
```

### 2. Collect the data

Our data pipeline uses RSS feeds to get the article links and then uses them to extract the text
```bash
python data_collection.py collect
```


### 3. Build the Fine-tuning Dataset (JSONL)

We create the train.jsonl, val.jsonl, and test.jsonl under data/processed/. Each line in the output has the format:


```json
{"text": "### METADATA\n{...}\n### INSTRUCTION\n...\n### ARTICLE\n..."}
```
```bash
python data_collection.py collect
```


### 4. Fine-tune the Model locally

Fine-tune the TinyLlama and save it to models/tinyllama-news/. The training parameters are configured at the beginning of the llama_finetuned_generator.py file

```bash
python llama_finetuned_generator.py train
```

#### 4. Generation of Articles (interactive)

The user will have different options for generating the article: 
- User prompt where they can type their own prompt
- Premade prompt where they just press enter and generate from a predefined prompt
- Dataset example, which samples a title from the data/processed/test.jsonl

Generated articles are saved automatically as txt files to models/outputs/ directory.

```bash
python llama_finetuned_generator.py generate
```

#### 5. Evaluate Quality
```python
evaluator = ArticleEvaluator()
evaluation = evaluator.evaluate_article(article)
```

## Gaming News Sources

- IGN
- GameSpot
- Polygon
- Kotaku
- PC Gamer
- Eurogamer
- Rock Paper Shotgun

## Technologies used

| Tool / Library                  | Purpose                            |
| ------------------------------- | ---------------------------------- |
| PyTorch                     | Training/inference backend         |
| Transformers (Hugging Face) | Model loading, Trainer, generation |
| Datasets (Hugging Face)     | JSONL dataset loading and mapping  |
| Accelerate                  | Trainer performance helpers        |
| Feedparser                  | RSS parsing                        |
| Requests                    | HTTP fetching                      |
| BeautifulSoup4              | HTML parsing + text extraction     |

## Output Completeness

To try and reduce incomplete generations, several measures were implemented:
- Include in the prompt the forcing of the ###END marker for the model
- Make sure that the models continues generation until the marker is produced or a cap is reached
- Use of a continuation nudge to make sure that the model doesn't restart generation and force it to follow structure and a clear ending

Even with these, there might still be some errors in the generation, which mean that factual accuracy is not guaranteed and the generation should be always considered draft which needs verification.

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

- **Human Review**: All AI-generated content should be reviewed by humans before publication

- **Transparency**: Disclosure that content is AI-generated should be included to preserve customer trust

- **Source Attribution**: RAG implementation provides source references for generated content

- **Factual Accuracy**: Using retrieval-augmented generation helps ground content in real informatio