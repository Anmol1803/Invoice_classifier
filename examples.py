
"""
Example usage of the Invoice Classification API
Demonstrates various ways to interact with the API
"""

import requests
import json
from typing import List, Dict
import time

class InvoiceClassifier:
    """Client for Invoice Classification API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def predict(self, text: str) -> Dict:
        """Classify a single invoice"""
        response = self.session.post(
            f"{self.base_url}/predict",
            json={"text": text}
        )
        response.raise_for_status()
        return response.json()
    
    def predict_batch(self, texts: List[str]) -> Dict:
        """Classify multiple invoices"""
        response = self.session.post(
            f"{self.base_url}/predict-batch",
            json={"texts": texts}
        )
        response.raise_for_status()
        return response.json()
    
    def get_info(self) -> Dict:
        """Get model information"""
        response = self.session.get(f"{self.base_url}/info")
        response.raise_for_status()
        return response.json()
    
    def health_check(self) -> bool:
        """Check API health"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            return response.status_code == 200
        except:
            return False


# ==================== Example 1: Single Invoice ====================

def example_single_invoice():
    """Example 1: Classify a single invoice"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Single Invoice Classification")
    print("="*70)
    
    classifier = InvoiceClassifier()
    
    # Check API health
    if not classifier.health_check():
        print("✗ API is not running. Please start it with: python app.py")
        return
    
    # Classify a single invoice
    invoice_text = "AWS monthly cloud hosting bill for production servers"
    
    print(f"\nInvoice Text: {invoice_text}")
    print("-" * 70)
    
    try:
        result = classifier.predict(invoice_text)
        print(f"Category: {result['category']}")
        print(f"Confidence: {result['confidence']:.2%}")
    except Exception as e:
        print(f"Error: {e}")


# ==================== Example 2: Batch Classification ====================

def example_batch_classification():
    """Example 2: Classify multiple invoices in batch"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Batch Invoice Classification")
    print("="*70)
    
    classifier = InvoiceClassifier()
    
    if not classifier.health_check():
        print("✗ API is not running")
        return
    
    # Multiple invoices to classify
    invoices = [
        "FedEx Express shipping charges",
        "Microsoft Office 365 subscription",
        "Monthly electricity bill - Office Space",
        "Paper and office supplies from Staples",
        "Airline ticket booking - Delhi to Mumbai",
        "Raw materials for manufacturing"
    ]
    
    print(f"\nClassifying {len(invoices)} invoices...")
    print("-" * 70)
    
    try:
        results = classifier.predict_batch(invoices)
        
        # Display results in a formatted table
        print(f"\n{'#':<3} {'Category':<20} {'Confidence':<12} {'Invoice Text':<35}")
        print("-" * 70)
        
        for idx, pred in enumerate(results['predictions'], 1):
            text_preview = pred['text'][:33] + ".." if len(pred['text']) > 35 else pred['text']
            print(f"{idx:<3} {pred['category']:<20} {pred['confidence']:>10.2%}   {text_preview:<35}")
    
    except Exception as e:
        print(f"Error: {e}")


# ==================== Example 3: Category Distribution ====================

def example_category_distribution():
    """Example 3: Analyze category distribution"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Category Distribution Analysis")
    print("="*70)
    
    classifier = InvoiceClassifier()
    
    if not classifier.health_check():
        print("✗ API is not running")
        return
    
    # Sample invoices
    invoices = [
        "DHL shipping for warehouse",
        "Blue Dart courier charges",
        "Amazon logistics",
        "Excel spreadsheet software",
        "Salesforce CRM subscription",
        "Internet broadband bill",
        "Electricity charges",
        "Office chair",
        "Computer keyboard",
        "Flight booking",
        "Hotel reservation",
        "Restaurant expense",
    ]
    
    print(f"\nAnalyzing {len(invoices)} invoices...")
    
    try:
        results = classifier.predict_batch(invoices)
        
        # Count by category
        category_counts = {}
        for pred in results['predictions']:
            cat = pred['category']
            category_counts[cat] = category_counts.get(cat, 0) + 1
        
        # Display distribution
        print("\n" + "-" * 70)
        print("Category Distribution:")
        print("-" * 70)
        
        for category in sorted(category_counts.keys()):
            count = category_counts[category]
            percentage = (count / len(invoices)) * 100
            bar = "█" * int(percentage / 5)
            print(f"{category:<20} {count:>3} ({percentage:>5.1f}%) {bar}")
    
    except Exception as e:
        print(f"Error: {e}")


# ==================== Example 4: Model Information ====================

def example_model_info():
    """Example 4: Display model information"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Model Information")
    print("="*70)
    
    classifier = InvoiceClassifier()
    
    if not classifier.health_check():
        print("✗ API is not running")
        return
    
    try:
        info = classifier.get_info()
        
        print("\nModel Configuration:")
        print("-" * 70)
        print(f"Model Type: {info['model_type']}")
        print(f"Vectorizer: {info['vectorizer_type']}")
        print(f"Accuracy: {info['accuracy']:.2%}")
        
        print("\nSupported Categories:")
        print("-" * 70)
        for idx, category in enumerate(info['categories'], 1):
            count = info['training_samples_per_category'].get(category, 0)
            print(f"{idx}. {category:<20} ({count} training samples)")
    
    except Exception as e:
        print(f"Error: {e}")


# ==================== Example 5: Real-World Scenario ====================

def example_real_world_scenario():
    """Example 5: Real-world invoice processing scenario"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Real-World Invoice Processing")
    print("="*70)
    
    classifier = InvoiceClassifier()
    
    if not classifier.health_check():
        print("✗ API is not running")
        return
    
    # Simulate a batch of invoices received
    invoices_received = {
        "INV-001": "Amazon Web Services cloud infrastructure monthly bill",
        "INV-002": "Staples office supplies - paper, pens, folders",
        "INV-003": "UPS Next Day Air shipping charges",
        "INV-004": "Electricity bill - March 2024 consumption",
        "INV-005": "Delta Airlines employee flight ticket",
        "INV-006": "Raw cotton material for garment production",
    }
    
    print(f"\nProcessing {len(invoices_received)} invoices...")
    print("-" * 70)
    
    try:
        results = classifier.predict_batch(list(invoices_received.values()))
        
        print(f"\n{'Invoice':<12} {'Description':<40} {'Category':<20} {'Confidence'}")
        print("-" * 92)
        
        for (inv_id, text), pred in zip(invoices_received.items(), results['predictions']):
            text_short = text[:38] + ".." if len(text) > 40 else text
            print(f"{inv_id:<12} {text_short:<40} {pred['category']:<20} {pred['confidence']:>6.2%}")
        
        # Summary statistics
        print("\n" + "-" * 92)
        print("Summary Statistics:")
        print("-" * 92)
        
        total = len(results['predictions'])
        avg_confidence = sum(p['confidence'] for p in results['predictions']) / total
        
        print(f"Total Invoices: {total}")
        print(f"Average Confidence: {avg_confidence:.2%}")
        
        # Find lowest confidence
        lowest = min(results['predictions'], key=lambda x: x['confidence'])
        print(f"Lowest Confidence: {lowest['category']} ({lowest['confidence']:.2%})")
    
    except Exception as e:
        print(f"Error: {e}")


# ==================== Example 6: Performance Benchmark ====================

def example_performance_benchmark():
    """Example 6: Benchmark API performance"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Performance Benchmark")
    print("="*70)
    
    classifier = InvoiceClassifier()
    
    if not classifier.health_check():
        print("✗ API is not running")
        return
    
    test_text = "AWS monthly cloud hosting bill"
    num_requests = 20
    
    print(f"\nBenchmarking {num_requests} requests...")
    print("-" * 70)
    
    times = []
    
    for i in range(num_requests):
        start = time.time()
        try:
            classifier.predict(test_text)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
            
            if (i + 1) % 5 == 0:
                print(f"  Completed {i + 1}/{num_requests} requests...")
        except Exception as e:
            print(f"  Error on request {i + 1}: {e}")
    
    # Calculate statistics
    if times:
        print("\n" + "-" * 70)
        print("Performance Results:")
        print("-" * 70)
        print(f"Min Time: {min(times):.2f}ms")
        print(f"Max Time: {max(times):.2f}ms")
        print(f"Avg Time: {sum(times)/len(times):.2f}ms")
        print(f"Median Time: {sorted(times)[len(times)//2]:.2f}ms")
        print(f"Total Time: {sum(times):.2f}ms")
        print(f"Requests/sec: {1000/(sum(times)/len(times)):.2f}")


# ==================== Main ====================

def main():
    """Run all examples"""
    print("\n" + "█"*70)
    print("INVOICE CLASSIFICATION API - USAGE EXAMPLES")
    print("█"*70)
    
    examples = [
        ("Single Invoice", example_single_invoice),
        ("Batch Classification", example_batch_classification),
        ("Category Distribution", example_category_distribution),
        ("Model Information", example_model_info),
        ("Real-World Scenario", example_real_world_scenario),
        ("Performance Benchmark", example_performance_benchmark),
    ]
    
    for idx, (name, func) in enumerate(examples, 1):
        try:
            func()
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
            break
        except Exception as e:
            print(f"Error in {name}: {e}")
    
    print("\n" + "█"*70)
    print("Examples completed!")
    print("█"*70 + "\n")


if __name__ == "__main__":
    main()
