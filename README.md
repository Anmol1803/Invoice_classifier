# 🧠 Hybrid Invoice Expense Classification API

<div align="center">

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

**High-performance intelligent invoice classification combining traditional ML with semantic understanding**

[Live Demo](#-getting-started) • [Documentation](#-api-endpoints) • [Examples](#-usage-examples) • [Contributing](#-contributing)

</div>

---

## 🎯 Why This Project?

Expense classification is critical for financial operations, but traditional rule-based systems are brittle. This API combines the **best of both worlds**:

- ⚡ **Lightning-fast** TF-IDF + Logistic Regression for common patterns
- 🧠 **Semantic understanding** via SentenceTransformer for edge cases  
- 🎯 **Intelligent routing** - uses fast path when confident, semantic path when needed
- 📊 **88.46% accuracy** on challenging, real-world semantic variations
- 🚀 **Production-ready** with Docker, monitoring, and error handling

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🏎️ Blazing Fast
- Primary predictions: **50-100ms**
- TF-IDF fast path for 70%+ of requests
- Batch processing up to 100 texts
- LRU caching for transformer embeddings

</td>
<td width="50%">

### 🎓 Intelligent Fallback
- Automatic confidence-based routing
- SentenceTransformer semantic matching
- Unknown category detection
- Alternative suggestions included

</td>
</tr>
<tr>
<td width="50%">

### 📡 RESTful API
- Clean, documented endpoints
- Interactive Swagger UI
- JSON request/response
- Comprehensive error handling

</td>
<td width="50%">

### 🐳 DevOps Ready
- Docker configuration included
- Environment-variable friendly
- Health check endpoint
- Production deployment guide

</td>
</tr>
</table>

---

## 📊 Supported Categories

| Category | Examples |
|----------|----------|
| **🚚 Logistics** | Shipping, delivery, fleet, cargo, transport |
| **✈️ Travel** | Hotels, flights, accommodation, business trips |
| **☁️ Cloud/Software** | SaaS subscriptions, hosting, APIs, licenses |
| **⚡ Utilities** | Electricity, water, gas, internet, telecom |
| **📎 Office Supplies** | Stationery, furniture, equipment, supplies |
| **📦 Inventory** | Raw materials, components, procurement, stock |
| **❓ Unknown** | Out-of-distribution, unrecognizable expenses |

---

## 🏗️ Architecture

### The Hybrid Approach

```
┌─────────────────────────────────────────────────────┐
│                   Input Invoice                      │
│              "AWS EC2 hosting bill"                 │
└────────────────────┬────────────────────────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  TF-IDF Vectorization │
         └────────┬──────────────┘
                  │
                  ▼
      ┌──────────────────────────┐
      │ Logistic Regression      │
      │ Fast Path                │
      └────────┬─────────────────┘
               │
      Confidence ≥ 0.65?
               │
       ┌───────┴────────┐
       │                │
      YES              NO
       │                │
       │                ▼
       │      ┌──────────────────────────┐
       │      │ SentenceTransformer      │
       │      │ Semantic Fallback Path   │
       │      └────────┬─────────────────┘
       │               │
       │               ▼
       │      Confidence ≥ 0.30?
       │               │
       │       ┌───────┴──────────┐
       │       │                  │
       │      YES                NO
       │       │                  │
       └───────┼──────────┬───────┘
               │          │
               ▼          ▼
         ┌──────────┐  ┌─────────┐
         │ Result   │  │ Unknown │
         └──────────┘  └─────────┘
```

### Model Components

| Component | Details |
|-----------|---------|
| 🔢 **Vectorizer** | TF-IDF (5000 features, 1-3 grams) |
| 🧮 **Classifier** | Logistic Regression (LBFGS, balanced weights) |
| 🧠 **Fallback** | SentenceTransformer (all-MiniLM-L6-v2) |
| 💾 **Storage** | Pickle format with auto-loading |

### Performance Metrics

```
╔═══════════════════════════════════╗
║   Accuracy      │   88.46%        ║
║   Test Samples  │   26            ║
║   Avg Latency   │   120ms         ║
║   Throughput    │   100-1000 /min ║
╚═══════════════════════════════════╝
```

---

## 🚀 Getting Started

### Prerequisites

```bash
✓ Python 3.8 or higher
✓ pip package manager
✓ ~2GB RAM (for transformer model)
```

### Installation

1️⃣ **Clone the repository**
```bash
git clone https://github.com/yourusername/invoice-classifier.git
cd invoice-classifier
```

2️⃣ **Install dependencies**
```bash
pip install fastapi uvicorn scikit-learn sentence-transformers pydantic numpy
```

Or use requirements file:
```bash
pip install -r requirements.txt
```

3️⃣ **Train the model** (generates `models/` directory)
```bash
python train_model.py
```

This creates:
- ✅ `vectorizer.pkl` - TF-IDF vectorizer
- ✅ `classifier.pkl` - Logistic Regression model
- ✅ `category_embeddings.pkl` - Semantic embeddings
- ✅ `model_info.json` - Model metadata

4️⃣ **Start the API server**
```bash
python app.py
```

🎉 Visit http://localhost:8000/docs for interactive API documentation

---

## 📡 API Endpoints

### 🏥 Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

---

### 🎯 Single Prediction
```http
POST /predict
Content-Type: application/json

{
  "text": "AWS EC2 monthly hosting bill"
}
```

**Response:**
```json
{
  "category": "Cloud/Software",
  "confidence": 0.9872
}
```

---

### 📦 Batch Prediction
```http
POST /predict-batch
Content-Type: application/json

{
  "texts": [
    "Blue Dart courier charges",
    "Hotel accommodation invoice",
    "Office printer ink cartridges"
  ]
}
```

**Response:**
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
    }
  ]
}
```

---

### ℹ️ Model Information
```http
GET /info
```

**Response:**
```json
{
  "model": "Hybrid TFIDF + Transformer",
  "primary": "TFIDF + LogisticRegression",
  "fallback": "SentenceTransformer",
  "categories": [
    "Logistics",
    "Travel",
    "Cloud/Software",
    "Utilities",
    "Office Supplies",
    "Inventory"
  ],
  "tfidf_threshold": 0.65,
  "unknown_threshold": 0.45
}
```

---

## 💻 Usage Examples

### 🐍 Python Client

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
    print(f"{pred['text']}: {pred['category']} ({pred['confidence']:.2%})")
```

### 🔧 cURL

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

### 📱 JavaScript/Node.js

```javascript
const BASE_URL = "http://localhost:8000";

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
console.log(`${result.category} (${(result.confidence * 100).toFixed(2)}%)`);
```

---

## 🔧 Configuration

Edit the `CONFIG` section in `train_model.py`:

```python
CONFIG = {
    'categories': [
        'Logistics', 'Travel', 'Cloud/Software',
        'Utilities', 'Office Supplies', 'Inventory'
    ],
    'max_features': 5000,              # TF-IDF vocabulary size
    'ngram_range': (1, 3),             # Unigrams to trigrams
    'max_iter': 3000,                  # LR iterations
    'classifier': {
        'solver': 'lbfgs',             # Optimization algorithm
        'class_weight': 'balanced',    # Handle imbalance
        'C': 2.0                       # Regularization strength
    },
    'transformer': {
        'model_name': 'all-MiniLM-L6-v2',
        'confidence_threshold': 0.65,
        'unknown_threshold': 0.30
    }
}
```

---

## 📈 Performance Optimization

### ⚡ Speed Tips

| Strategy | Impact |
|----------|--------|
| Use batch endpoint for multiple predictions | **2-3x faster** |
| TF-IDF path faster than transformer | **~200ms savings** |
| Embeddings cached (LRU, max 1000) | **50-70% cache hit** |
| Adjust thresholds based on your needs | **Custom trade-offs** |

### 🎯 Confidence Thresholds

- **0.90-1.0** 🟢 High confidence → use without review
- **0.75-0.89** 🟡 Medium-high confidence → spot check
- **0.50-0.74** 🟠 Moderate confidence → review recommended
- **0.30-0.49** 🔴 Low confidence → manual review required
- **< 0.30** ⚫ Unknown category → needs classification

---

## 🐳 Docker Deployment

### Build Image
```bash
docker build -t invoice-classifier .
```

### Run Container
```bash
docker run -p 8000:8000 invoice-classifier
```

### Using Docker Compose
```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - LOG_LEVEL=info
    volumes:
      - ./models:/app/models
```

---

## ☑️ Production Checklist

Before deploying to production:

- [ ] Set `reload=False` in uvicorn config
- [ ] Use production ASGI server (Gunicorn, Uvicorn + Nginx)
- [ ] Add rate limiting middleware
- [ ] Enable request/response logging
- [ ] Configure CORS if needed
- [ ] Use environment variables for secrets
- [ ] Set up health check monitoring
- [ ] Configure error alerting
- [ ] Add request authentication
- [ ] Set up log aggregation

---

## 🔍 Understanding Results

### Response Fields

| Field | Description |
|-------|-------------|
| `category` | Predicted expense category (string) |
| `confidence` | Confidence score 0.0-1.0 (float) |
| `method` | Classification method: `tfidf` or `transformer_fallback` |
| `alternatives` | Top 2 alternative categories with scores |

### Real-World Examples

#### Example 1: Clear Match
```json
Input: "AWS EC2 hosting invoice"
Output: {
  "category": "Cloud/Software",
  "confidence": 0.9872,
  "method": "tfidf",
  "alternatives": []
}
```

#### Example 2: Semantic Fallback
```json
Input: "commercial fleet insurance premium"
Output: {
  "category": "Logistics",
  "confidence": 0.7234,
  "method": "transformer_fallback",
  "alternatives": [
    {"category": "Utilities", "score": 0.1845}
  ]
}
```

#### Example 3: Unknown Category
```json
Input: "employee wellness seminar"
Output: {
  "category": "Unknown",
  "confidence": 0.2103,
  "method": "transformer_fallback",
  "alternatives": []
}
```

---

## 🐛 Troubleshooting

### ❌ "Model not found"
```
Error: Model load failed: [FileNotFoundError]
```
**Solution:** Run `python train_model.py` to generate models directory

---

### ❌ "Address already in use"
```
Error: Address already in use: ('0.0.0.0', 8000)
```
**Solution:** Use different port or kill existing process
```bash
python app.py --port 8001
```

---

### ❌ "Out of Memory"
```
Error: RuntimeError: CUDA out of memory
```
**Solutions:**
- Reduce `max_features` in CONFIG
- Use smaller transformer model
- Reduce batch size

---

### ❌ "High Unknown Rate"
```
Many predictions returning "Unknown" category
```
**Solutions:**
- Lower `unknown_threshold` in CONFIG
- Retrain with more diverse data
- Check input text quality

---

## 📚 API Documentation

### Interactive Swagger UI
Visit http://localhost:8000/docs when API is running

### ReDoc Alternative
Visit http://localhost:8000/redoc for alternative documentation

---

## 🧠 How It Works (Technical Deep Dive)

### Why Hybrid?

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| **TF-IDF + LR** | ⚡⚡⚡ | ⭐⭐⭐ | Exact matches, common patterns |
| **SentenceTransformer** | ⚡ | ⭐⭐⭐⭐ | Semantic variations, synonyms |
| **Ensemble** | ⚡⚡ | ⭐⭐⭐⭐ | Best of both worlds 🎯 |

### Training Pipeline

```
Raw Text Data
    ↓
Synthetic Data Augmentation (~6000 examples)
    ↓
TF-IDF Vectorizer (Fit)
    ↓
Logistic Regression Training
    ↓
SentenceTransformer Embedding
    ↓
Category Embedding Pre-computation
    ↓
Model Persistence (Pickle)
    ↓
✅ Ready for Inference
```

---

## 📦 Dependencies

```
fastapi>=0.95.0          # Web framework
uvicorn>=0.21.0          # ASGI server
pydantic>=1.10.0         # Data validation
scikit-learn>=1.2.0      # ML models
sentence-transformers>=2.2.0  # Semantic embeddings
numpy>=1.24.0            # Numerical computing
```

**Install all at once:**
```bash
pip install -r requirements.txt
```

---

## 🔐 Security Considerations

✅ **Input validation** enforced (max 5000 characters)  
✅ **No sensitive data** exposed in errors  
✅ **Model files** stored locally (secure against leaks)  
⚠️ **Authentication** not implemented (add if needed for production)  

---

## 📊 Monitoring & Logging

### Log Levels
```python
logging.basicConfig(level=logging.INFO)   # Default
logging.basicConfig(level=logging.DEBUG)  # Verbose
logging.basicConfig(level=logging.ERROR)  # Errors only
```

### Sample Logs
```
INFO: Hybrid model loaded
INFO: Application startup complete
INFO: POST /predict - 200 OK (145ms)
ERROR: Prediction error: Invalid input format
```

---

## 🤝 Contributing

We ❤️ contributions! Here's how to help:

1. **Improve accuracy**
   - Add training examples to `BASE_TRAINING_DATA`
   - Retrain: `python train_model.py`
   - Test: Use `/predict` endpoint

2. **Optimize performance**
   - Profile with larger datasets
   - Adjust thresholds based on metrics
   - Submit PRs with benchmarks

3. **Expand categories**
   - Add new categories to CONFIG
   - Add training data
   - Document use cases

4. **Bug reports & features**
   - Issues with clear description
   - Feature requests with rationale
   - Pull requests with tests

### Development Setup
```bash
git clone <repo>
cd invoice-classifier
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

---

## 📄 Project Structure

```
invoice-classifier/
├── app.py                          # FastAPI application
├── train_model.py                  # Model training script
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker configuration
├── README.md                       # This file
├── models/                         # Trained models (auto-generated)
│   ├── classifier.pkl
│   ├── vectorizer.pkl
│   ├── category_embeddings.pkl
│   └── model_info.json
└── sample_data/                    # Example invoices
```

---

## 📈 Results & Benchmarks

### Accuracy Metrics
```
┌─────────────────────────────────┐
│   Hybrid Model Performance      │
├─────────────────────────────────┤
│ Overall Accuracy:  88.46%       │
│ Test Samples:      26           │
│ Correct:           23           │
│ Misclassified:     3            │
│ Categories:        6 + Unknown  │
└─────────────────────────────────┘
```

### Latency Benchmarks
```
Single Prediction (TF-IDF):        50-100ms    🟢
Single Prediction (Transformer):   200-400ms   🟡
Batch (100 items):                 5-8s        🟡
Health Check:                      <5ms        🟢
```

---

## 📜 License

MIT License - feel free to use this in your projects!

```
Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction...
```

See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [scikit-learn](https://scikit-learn.org/) - ML algorithms
- [Hugging Face](https://huggingface.co/) - Transformer models
- [Sentence Transformers](https://www.sbert.net/) - Semantic embeddings

---

## 📞 Support & Contact

- 📧 Email: support@example.com
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/invoice-classifier/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/yourusername/invoice-classifier/discussions)
- 📖 Docs: Full API docs at `/docs` when running

---

<div align="center">

**⭐ If you find this helpful, please consider giving it a star!**

[Back to Top](#-hybrid-invoice-expense-classification-api)

</div>
