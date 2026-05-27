
# Hybrid Invoice Expense Classification API

A high-performance FastAPI application for intelligent invoice and expense classification using a hybrid machine learning approach combining TF-IDF + Logistic Regression with semantic fallback via SentenceTransformer.



## 🎯 Features

- **Hybrid Classification Architecture**: Combines fast statistical methods with semantic understanding
- **Primary Model**: TF-IDF vectorization + Logistic Regression (high-speed, interpretable)
- **Fallback Model**: SentenceTransformer semantic matching (contextual understanding)
- **Confidence-Based Routing**: Automatically routes to most appropriate classifier
- **Unknown Category Support**: Identifies out-of-distribution inputs
- **Batch Processing**: Classify multiple invoices efficiently in a single request
- **RESTful API**: Clean, documented endpoints with automatic Swagger UI

## 📊 Supported Categories

1. **Logistics** - Shipping, delivery, fleet, cargo, transport expenses
2. **Travel** - Hotels, flights, accommodation, business trips
3. **Cloud/Software** - SaaS subscriptions, hosting, APIs, licenses
4. **Utilities** - Electricity, water, gas, internet, telecom
5. **Office Supplies** - Stationery, furniture, equipment, supplies
6. **Inventory** - Raw materials, components, procurement, stock
7. **Unknown** - Unrecognizable or out-of-distribution expenses

## 🏗️ Architecture

invoice-classifier/

app.py

train_model.py

requirements.txt

Dockerfile

README.md

models/
- classifier.pkl
- vectorizer.pkl
- category_embeddings.pkl
- config.json

sample_data/

tests/


### Classification Flow

```
Input Text
    ↓
TF-IDF Vectorization
    ↓
Logistic Regression
    ↓
Confidence >= 0.65?
    ├─ Yes → Return TF-IDF Result (Fast Path)
    └─ No ↓
       SentenceTransformer Encoding
           ↓
       Semantic Similarity Matching
           ↓
       Confidence >= 0.30?
           ├─ Yes → Return Transformer Result + Alternatives
           └─ No → Return "Unknown" Category
```


## Run Locally

python train_model.py

python app.py


### Model Components

| Component | Details |
|-----------|---------|
| **Vectorizer** | TF-IDF (max 5000 features, 1-3 grams) |
| **Classifier** | Logistic Regression (lbfgs solver, balanced class weights) |
| **Fallback** | SentenceTransformer (all-MiniLM-L6-v2) |
| **Storage** | pickle format (vectorizer, classifier, embeddings) |

### Confidence Thresholds

- **TF-IDF Threshold**: 0.65 (return immediately if exceeded)
- **Unknown Threshold**: 0.30 (mark as Unknown if below)
- **Semantic Match**: Cosine similarity between text and category embeddings

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
pip (Python package manager)
```

### Installation

1. **Clone or download** this repository

2. **Install dependencies**:
```bash
pip install fastapi uvicorn scikit-learn sentence-transformers
```

3. **Train the model** (generates `models/` directory):
```bash
python train_model.py
```
This creates:
- `vectorizer.pkl` - TF-IDF vectorizer
- `classifier.pkl` - Logistic Regression classifier
- `category_embeddings.pkl` - Pre-computed semantic embeddings
- `model_info.json` - Model metadata

4. **Start the API server**:
```bash
python app.py
```

The API will be available at `http://localhost:8000`

## 📡 API Endpoints

### Health Check
```
GET /health
```
Returns server and model status.

**Response**:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Single Prediction
```
POST /predict
```
Classify a single invoice description.

**Request**:
```json
{
  "text": "AWS EC2 monthly hosting bill"
}
```

**Response**:
```json
{
  "category": "Cloud/Software",
  "confidence": 0.9872
}
```

### Batch Prediction
```
POST /predict-batch
```
Classify multiple invoices (up to 100 at once).

**Request**:
```json
{
  "texts": [
    "Blue Dart courier charges",
    "Hotel accommodation invoice",
    "Office printer ink cartridges"
  ]
}
```

**Response**:
```json
{
  "predictions": [
    {
      "text": "Blue Dart courier charges",
      "category": "Logistics",
      "confidence": 0.8934,
      "method": "tfidf",
      "alternatives": []
    },
    {
      "text": "Hotel accommodation invoice",
      "category": "Travel",
      "confidence": 0.7621,
      "method": "transformer_fallback",
      "alternatives": [
        {"category": "Cloud/Software", "score": 0.2145}
      ]
    },
    {
      "text": "Office printer ink cartridges",
      "category": "Office Supplies",
      "confidence": 0.9245,
      "method": "tfidf",
      "alternatives": []
    }
  ]
}
```

### Model Information
```
GET /info
```
Returns model configuration and metadata.

**Response**:
```json
{
  "model": "Hybrid TFIDF + Transformer",
  "primary": "TFIDF + LogisticRegression",
  "fallback": "SentenceTransformer",
  "categories": ["Logistics", "Travel", "Cloud/Software", "Utilities", "Office Supplies", "Inventory"],
  "tfidf_threshold": 0.65,
  "unknown_threshold": 0.45
}
```

### API Root
```
GET /
```
Returns available endpoints.

## 📚 Usage Examples

### Python Client

```python
import requests

BASE_URL = "http://localhost:8000"

# Single prediction
response = requests.post(
    f"{BASE_URL}/predict",
    json={"text": "FedEx shipping fees for office supplies"}
)
result = response.json()
print(f"Category: {result['category']}")
print(f"Confidence: {result['confidence']}")

# Batch prediction
response = requests.post(
    f"{BASE_URL}/predict-batch",
    json={
        "texts": [
            "Azure subscription charge",
            "Electricity bill monthly",
            "DHL international shipping"
        ]
    }
)
results = response.json()
for pred in results['predictions']:
    print(f"{pred['text']}: {pred['category']} ({pred['confidence']})")
```

### cURL

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"AWS hosting bill"}'

# Batch prediction
curl -X POST http://localhost:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Flight ticket purchase",
      "Printer ink cartridges",
      "Cloud storage subscription"
    ]
  }'

# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/info
```

### JavaScript/Node.js

```javascript
const BASE_URL = "http://localhost:8000";

// Single prediction
async function classifyInvoice(text) {
  const response = await fetch(`${BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  return await response.json();
}

// Usage
const result = await classifyInvoice("AWS monthly invoice");
console.log(`Category: ${result.category}, Confidence: ${result.confidence}`);
```

## 🔧 Configuration

Edit `train_model.py` CONFIG section to customize:

```python
CONFIG = {
    'categories': [...],           # Expense categories
    'max_features': 5000,          # TF-IDF vocabulary size
    'ngram_range': (1, 3),         # Unigrams to trigrams
    'max_iter': 3000,              # Logistic Regression iterations
    'classifier': {
        'solver': 'lbfgs',         # Optimization algorithm
        'class_weight': 'balanced', # Handle class imbalance
        'C': 2.0                   # Regularization strength
    },
    'transformer': {
        'model_name': 'all-MiniLM-L6-v2',  # Sentence transformer
        'confidence_threshold': 0.65,
        'unknown_threshold': 0.60
    }
}
```

## 📈 Performance

### Metrics

- **Model Accuracy**: Cross-validated on training data
- **Response Time**: Single prediction ~50-100ms (TF-IDF path)
- **Fallback Latency**: 200-400ms (transformer path, includes embedding)
- **Throughput**: 100-1000 predictions/min (varies by hardware)

### Optimization Tips

1. **Use batch endpoint** for multiple predictions
2. **TF-IDF path is faster** - model tries this first
3. **Caching enabled** for transformer embeddings (LRU cache, max 1000)
4. **Adjust thresholds** based on your precision/recall needs

## 🔍 Understanding Results

### Response Fields

| Field | Description |
|-------|-------------|
| `category` | Predicted expense category |
| `confidence` | Confidence score (0.0 to 1.0) |
| `method` | Classification method used (`tfidf` or `transformer_fallback`) |
| `alternatives` | Top 2 alternative categories (if applicable) |

### Interpreting Confidence

- **0.90-1.0**: High confidence, likely correct
- **0.75-0.89**: Medium-high confidence, likely correct
- **0.50-0.74**: Moderate confidence, review recommended
- **0.30-0.49**: Low confidence, may need manual review
- **< 0.30**: Marked as "Unknown" category

## 🐛 Troubleshooting

### Model Not Found
```
Error: Model load failed
```
**Solution**: Run `python train_model.py` to generate models/

### Port Already in Use
```
Address already in use
```
**Solution**: Change port in app.py or kill existing process
```bash
python app.py --port 8001
```

### Out of Memory
**Solution**: Reduce `max_features` in CONFIG, or use smaller transformer model

### High Unknown Rate
**Solution**: Lower `unknown_threshold` in CONFIG or retrain with more data

## 📝 Training Data

The system includes synthetic training data generated from:

- **Base templates**: Core expressions for each category
- **Semantic profiles**: Rich contextual descriptions
- **Synonyms**: Variant terms and aliases
- **Augmentation**: Template-based synthetic samples (~6000 examples)

Add custom training data by editing `BASE_TRAINING_DATA` in `train_model.py`.

## 🚀 Deployment

### Docker
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install --no-cache-dir torch \
--index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python","app.py"]
```

Build and run:
```bash
docker build -t invoice-classifier .
docker run -p 8000:8000 invoice-classifier
```

### Production Checklist

- [ ] Set `reload=False` in uvicorn config
- [ ] Use production ASGI server (Gunicorn, etc.)
- [ ] Add rate limiting middleware
- [ ] Implement request logging
- [ ] Configure CORS if needed
- [ ] Use environment variables for secrets
- [ ] Monitor error rates and latency
- [ ] Set up health check monitoring

## 📄 API Documentation

### Interactive Docs

Once running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Input Validation

- **text length**: 1-5000 characters
- **batch size**: 1-100 texts per request
- **encoding**: UTF-8

### Error Codes

| Code | Error | Solution |
|------|-------|----------|
| 400 | Invalid input | Check request format |
| 422 | Validation error | Check field constraints |
| 500 | Model not loaded | Restart API or train model |
| 500 | Prediction error | Check input text format |

## 📦 Dependencies

```
fastapi>=0.95.0
uvicorn>=0.21.0
pydantic>=1.10.0
scikit-learn>=1.2.0
sentence-transformers>=2.2.0
numpy>=1.24.0
```

Install all at once:
```bash
pip install fastapi uvicorn pydantic scikit-learn sentence-transformers numpy
```

## 🔐 Security Notes

- Input validation enforced (max 5000 chars)
- No authentication implemented (add if needed)
- Error messages don't expose system details
- Model files stored locally (secure against leaks)

## 📊 Monitoring

### Logging

The API logs all predictions and errors:
```
INFO: Hybrid model loaded
INFO: Application startup complete
INFO: POST /predict - 200 OK
ERROR: Prediction error: [error message]
```

Customize logging level:
```python
logging.basicConfig(level=logging.DEBUG)  # More verbose
```

## 🤝 Contributing

To improve the classifier:

1. Add training examples to `BASE_TRAINING_DATA`
2. Adjust thresholds in CONFIG
3. Retrain: `python train_model.py`
4. Test: Use `/predict` endpoint
5. Evaluate performance


## 🎓 Technical Details

### Why Hybrid?

- **TF-IDF + LR**: Fast, interpretable, good for exact matches
- **SentenceTransformer**: Handles semantic variations, synonyms
- **Fallback routing**: Best of both worlds - speed when confident, accuracy when needed

### Training Process

1. **Data Preparation**: Generate synthetic training data
2. **TF-IDF Training**: Fit vectorizer and classifier
3. **Semantic Encoding**: Pre-compute embeddings for each category
4. **Model Saving**: Persist to disk for inference
5. **Validation**: Test on held-out examples


## Results

Hybrid model evaluation on challenging semantic test cases:

| Metric | Value |
|---------|------|
| Total Test Samples | 26 |
| Correct Predictions | 23 |
| Accuracy | 88.46% |
| Categories | 6 + Unknown |
| Architecture | TF-IDF + LR + SentenceTransformer |

Examples:

Input:
AWS EC2 hosting invoice
→ Cloud/Software

Input:
commercial fleet insurance premium
→ Logistics

Input:
employee wellness seminar
→ Unknown


---#   I n v o i c e _ c l a s s i f i e r  
 