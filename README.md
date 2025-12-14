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
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── gaming_news_generator.ipynb    # Main notebook with complete workflow
├── data/                          # Data storage
│   ├── raw/                       # Collected articles
│   └── processed/                 # Formatted training data
├── models/                        # Fine-tuned models
└── output/                        # Generated articles
```

## Setup

### Prerequisites

- Python 3.8 or higher
- OpenAI API key
- Sufficient API credits for fine-tuning

### Installation

#### 1. Install dependencies

**bash**
```bash
pip install -r requirements.txt
```

### 2. Download NLTK data

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 3. Set up OpenAI API key

**bash**
```bash
$env:OPENAI_API_KEY = "api-key"
```
... or create/modify the local **.env** file
```
OPENAI_API_KEY=your-api-key
```

## Step-by-Step Workflow

### 1. Collect Data
```python
collector = GamingNewsCollector(GAMING_NEWS_SOURCES, CONFIG)
articles = collector.collect_all()
raw_data_file = collector.save_raw_data()
```

### 2. Preprocess Data
```python
preprocessor = NewsPreprocessor()
formatted_data = preprocessor.prepare_for_finetuning(articles, format_type='chat')
splits = preprocessor.create_dataset_splits(formatted_data)
```

### 3. Fine-Tune Model
```python
fine_tuner = GPTFineTuner(client)
fine_tuner.upload_training_file('data/processed/train.jsonl')
job = fine_tuner.create_fine_tune_job(
    model="gpt-4.1-nano-2025-04-14",
    suffix="gaming-news",
    hyperparameters={"n_epochs": 3}
)
```

**Cost Information** (gpt-4.1-nano-2025-04-14):
- Training: $1.50 per 1M tokens

- Inference Input: $0.20 per 1M tokens

- Inference Output: $0.80 per 1M tokens

- **50% cheaper** than gpt-4o-mini, **81% cheaper** than gpt-3.5-turbo

#### 4. Generate Articles
```python
generator = GamingNewsGenerator(client, model_name="your-fine-tuned-model-id")
article = generator.generate_article(
    title="New Game Announcement",
    style="professional",
    outlet="IGN"
)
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

## Technologies Used

|||
| - | - |
| **OpenAI gpt-4.1-nano-2025-04-14** | Cost-effective fine-tuning model|
| **BeautifulSoup4** | Web scraping |
| **Feedparser** | RSS feed parsing |
| **NLTK** | Natural language processing |
| **Pandas/NumPy** | Data manipulation |
| **Matplotlib/Seaborn** | Data visualization |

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