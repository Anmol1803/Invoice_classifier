# Quick Start Guide

Get the Invoice Classification API up and running in 5 minutes.

## Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

## Installation & Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Train the Model

```bash
python train_model.py
```

Expected output:
```
============================================================
INVOICE EXPENSE CLASSIFICATION - MODEL TRAINING
============================================================
...
✓ Training complete
...
✓ Vectorizer saved: ./models/vectorizer.pkl
✓ Classifier saved: ./models/classifier.pkl
✓ Configuration saved: ./models/config.json
============================================================
All files saved successfully!
============================================================
```

### Step 3: Start the API Server

```bash
python app.py
```

You should see:
```
INFO:     Application started successfully
INFO:     Uvicorn running on http://0.0.0.0:8000
```

## Testing the API

### Option 1: Interactive Documentation

Open your browser and go to: **http://localhost:8000/docs**

You can test the API directly from the Swagger UI.

### Option 2: Using cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "AWS monthly cloud hosting bill"}'
```

Expected response:
```json
{
  "category": "Cloud/Software",
  "confidence": 0.9847
}
```

### Option 3: Using Python

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "AWS monthly cloud hosting bill"}
)
print(response.json())
```

### Option 4: Run Complete Test Suite

```bash
python test_api.py
```

### Option 5: Run Examples

```bash
python examples.py
```

## File Structure

```
.
├── app.py                 # FastAPI application
├── train_model.py         # Model training
├── requirements.txt       # Dependencies
├── README.md             # Full documentation
├── QUICKSTART.md         # This file
├── test_api.py           # API tests
├── examples.py           # Usage examples
├── Dockerfile            # Docker configuration
└── models/               # Generated after training
    ├── vectorizer.pkl
    ├── classifier.pkl
    └── config.json
```

## API Endpoints Summary

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/health` | Check API status |
| POST | `/predict` | Classify single invoice |
| POST | `/predict-batch` | Classify multiple invoices |
| GET | `/info` | Get model information |
| GET | `/docs` | Interactive documentation |

## Supported Categories

1. **Logistics** - Shipping, courier, freight, delivery
2. **Office Supplies** - Stationery, equipment, furniture
3. **Cloud/Software** - SaaS, cloud services, subscriptions
4. **Utilities** - Electricity, internet, phone, water
5. **Travel** - Flights, hotels, transportation, meals
6. **Inventory** - Raw materials, stock, procurement

## Example Requests

### Logistics
```json
{
  "text": "Blue Dart courier charges for warehouse delivery"
}
```

### Office Supplies
```json
{
  "text": "Printer ink and toner cartridges"
}
```

### Cloud/Software
```json
{
  "text": "AWS monthly cloud hosting bill"
}
```

### Utilities
```json
{
  "text": "Electricity bill for office"
}
```

### Travel
```json
{
  "text": "Flight ticket for business trip"
}
```

### Inventory
```json
{
  "text": "Raw materials purchase for production"
}
```

## Batch Processing

Classify multiple invoices at once:

```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Blue Dart courier charges",
      "Office stationery",
      "AWS cloud services"
    ]
  }'
```

## Troubleshooting

### Issue: Model files not found
**Solution**: Run `python train_model.py` to generate model files

### Issue: Port 8000 already in use
**Solution**: Use a different port: `python app.py --port 8001`

### Issue: Cannot import modules
**Solution**: Reinstall dependencies: `pip install -r requirements.txt --force-reinstall`

### Issue: Predictions seem wrong
**Solution**: Retrain the model with more examples or check the test results with `python test_api.py`

## Performance Tips

1. Use batch endpoint for multiple invoices
2. Reuse the same session/connection for multiple requests
3. For high-traffic scenarios, use a production server like Gunicorn

```bash
pip install gunicorn
gunicorn -w 4 -k uvicorn.workers.UvicornWorker app:app --bind 0.0.0.0:8000
```

## Docker Deployment

### Build Image
```bash
docker build -t invoice-classifier .
```

### Run Container
```bash
docker run -p 8000:8000 invoice-classifier
```

Access at: http://localhost:8000/docs

## Next Steps

1. Read the full [README.md](README.md) for detailed documentation
2. Run tests: `python test_api.py`
3. Explore examples: `python examples.py`
4. Check [Swagger UI](http://localhost:8000/docs) for interactive API docs
5. Add your own training data in `train_model.py` and retrain

## Support

For more information:
- Full Documentation: [README.md](README.md)
- FastAPI Docs: https://fastapi.tiangolo.com
- Scikit-learn: https://scikit-learn.org
- Uvicorn: https://www.uvicorn.org

---

**Status**: ✅ Ready to use!

Happy classifying! 🚀 
