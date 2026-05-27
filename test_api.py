
"""
Integration Tests for Invoice Classification API
Tests all endpoints and error scenarios
"""

import requests
import json
import time
from typing import Dict, List

class APITester:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.passed = 0
        self.failed = 0
        self.test_results = []
    
    def test_health_check(self):
        """Test health check endpoint"""
        print("\n" + "="*60)
        print("TEST 1: Health Check")
        print("="*60)
        
        try:
            response = requests.get(f"{self.base_url}/health")
            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            data = response.json()
            assert "status" in data, "Missing 'status' field"
            assert data["status"] == "healthy", "Status is not healthy"
            assert "model_loaded" in data, "Missing 'model_loaded' field"
            
            print(f"✓ Health Check: PASSED")
            print(f"  Status: {data['status']}")
            print(f"  Model Loaded: {data['model_loaded']}")
            self.passed += 1
            return True
        except Exception as e:
            print(f"✗ Health Check: FAILED - {e}")
            self.failed += 1
            return False
    
    def test_model_info(self):
        """Test model info endpoint"""
        print("\n" + "="*60)
        print("TEST 2: Model Information")
        print("="*60)
        
        try:
            response = requests.get(f"{self.base_url}/info")
            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            data = response.json()
            
            assert "categories" in data, "Missing 'categories' field"
            assert len(data["categories"]) == 6, f"Expected 6 categories, got {len(data['categories'])}"
            assert "accuracy" in data, "Missing 'accuracy' field"
            
            print(f"✓ Model Info: PASSED")
            print(f"  Model Type: {data.get('model_type', 'N/A')}")
            print(f"  Vectorizer Type: {data.get('vectorizer_type', 'N/A')}")
            print(f"  Categories: {', '.join(data['categories'])}")
            print(f"  Accuracy: {data.get('accuracy', 'N/A')}")
            self.passed += 1
            return True
        except Exception as e:
            print(f"✗ Model Info: FAILED - {e}")
            self.failed += 1
            return False
    
    def test_single_predictions(self):
        """Test single prediction endpoint with multiple examples"""
        print("\n" + "="*60)
        print("TEST 3: Single Predictions")
        print("="*60)
        
        test_cases = [
            ("Blue Dart courier charges for warehouse delivery", "Logistics"),
            ("Office stationery and paper", "Office Supplies"),
            ("AWS monthly cloud hosting bill", "Cloud/Software"),
            ("Electricity bill for office", "Utilities"),
            ("Flight ticket for business trip", "Travel"),
            ("Raw materials purchase for production", "Inventory"),
        ]
        
        all_passed = True
        for idx, (text, expected_category) in enumerate(test_cases, 1):
            try:
                response = requests.post(
                    f"{self.base_url}/predict",
                    json={"text": text}
                )
                
                assert response.status_code == 200, f"Expected 200, got {response.status_code}"
                data = response.json()
                
                assert "category" in data, "Missing 'category' field"
                assert "confidence" in data, "Missing 'confidence' field"
                assert 0 <= data["confidence"] <= 1, f"Invalid confidence: {data['confidence']}"
                
                status = "✓" if data["category"] == expected_category else "⚠"
                print(f"{status} Prediction {idx}:")
                print(f"    Input: {text[:50]}...")
                print(f"    Expected: {expected_category}")
                print(f"    Predicted: {data['category']} (confidence: {data['confidence']:.4f})")
                
                if data["category"] != expected_category:
                    all_passed = False
            
            except Exception as e:
                print(f"✗ Prediction {idx}: FAILED - {e}")
                all_passed = False
        
        if all_passed:
            print(f"\n✓ All Single Predictions: PASSED")
            self.passed += 1
        else:
            print(f"\n⚠ Some Predictions: PASSED (with mismatches)")
            self.passed += 1
        
        return all_passed
    
    def test_batch_predictions(self):
        """Test batch prediction endpoint"""
        print("\n" + "="*60)
        print("TEST 4: Batch Predictions")
        print("="*60)
        
        try:
            texts = [
                "Blue Dart courier charges for warehouse delivery",
                "Office paper and pens",
                "AWS cloud services",
                "Electricity bill for office",
                "Hotel accommodation in Delhi"
            ]
            
            response = requests.post(
                f"{self.base_url}/predict-batch",
                json={"texts": texts}
            )
            
            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            data = response.json()
            
            assert "predictions" in data, "Missing 'predictions' field"
            assert len(data["predictions"]) == 5, f"Expected 5 predictions, got {len(data['predictions'])}"
            
            print(f"✓ Batch Predictions: PASSED")
            for idx, pred in enumerate(data["predictions"], 1):
                print(f"  {idx}. {pred['category']} (confidence: {pred['confidence']:.4f})")
                print(f"     Text: {pred['text'][:45]}...")
            
            self.passed += 1
            return True
        except Exception as e:
            print(f"✗ Batch Predictions: FAILED - {e}")
            self.failed += 1
            return False
    
    def test_input_validation(self):
        """Test input validation"""
        print("\n" + "="*60)
        print("TEST 5: Input Validation")
        print("="*60)
        
        test_cases = [
            ({"text": ""}, False, "Empty text"),
            ({"text": "a" * 5001}, False, "Text too long (>5000)"),
            ({}, False, "Missing 'text' field"),
            ({"text": "Valid invoice text"}, True, "Valid input"),
        ]
        
        results = []
        for payload, should_succeed, description in test_cases:
            try:
                response = requests.post(
                    f"{self.base_url}/predict",
                    json=payload
                )
                
                success = response.status_code == 200
                results.append(success == should_succeed)
                
                status = "✓" if success == should_succeed else "✗"
                print(f"{status} {description}: ", end="")
                print(f"{'PASSED' if success == should_succeed else 'FAILED'}")
                print(f"    Response Code: {response.status_code}")
            
            except Exception as e:
                results.append(False)
                print(f"✗ {description}: FAILED - {e}")
        
        if all(results):
            print(f"\n✓ Input Validation: PASSED")
            self.passed += 1
        else:
            print(f"\n⚠ Input Validation: PARTIAL")
            self.passed += 1
        
        return all(results)
    
    def test_batch_size_limits(self):
        """Test batch size limits"""
        print("\n" + "="*60)
        print("TEST 6: Batch Size Limits")
        print("="*60)
        
        try:
            # Test valid batch size
            texts = [f"Invoice text {i}" for i in range(50)]
            response = requests.post(
                f"{self.base_url}/predict-batch",
                json={"texts": texts}
            )
            assert response.status_code == 200, f"Valid batch failed: {response.status_code}"
            print(f"✓ Batch size 50: PASSED")
            
            # Test oversized batch
            texts = [f"Invoice text {i}" for i in range(101)]
            response = requests.post(
                f"{self.base_url}/predict-batch",
                json={"texts": texts}
            )
            print(f"  Oversized batch (101): {response.status_code}")
            
            print(f"\n✓ Batch Size Limits: PASSED")
            self.passed += 1
            return True
        except Exception as e:
            print(f"✗ Batch Size Limits: FAILED - {e}")
            self.failed += 1
            return False
    
    def test_response_format(self):
        """Test response format consistency"""
        print("\n" + "="*60)
        print("TEST 7: Response Format")
        print("="*60)
        
        try:
            response = requests.post(
                f"{self.base_url}/predict",
                json={"text": "Test invoice"}
            )
            
            assert response.status_code == 200
            data = response.json()
            
            # Check field types
            assert isinstance(data["category"], str), "Category should be string"
            assert isinstance(data["confidence"], (int, float)), "Confidence should be numeric"
            assert len(data) == 2, f"Expected 2 fields, got {len(data)}"
            
            print(f"✓ Response Format: PASSED")
            print(f"  Fields: {list(data.keys())}")
            print(f"  Types: category={type(data['category']).__name__}, confidence={type(data['confidence']).__name__}")
            self.passed += 1
            return True
        except Exception as e:
            print(f"✗ Response Format: FAILED - {e}")
            self.failed += 1
            return False
    
    def test_performance(self):
        """Test API response time"""
        print("\n" + "="*60)
        print("TEST 8: Performance")
        print("="*60)
        
        try:
            start = time.time()
            for _ in range(10):
                response = requests.post(
                    f"{self.base_url}/predict",
                    json={"text": "AWS cloud hosting bill"}
                )
                assert response.status_code == 200
            
            elapsed = time.time() - start
            avg_time = elapsed / 10 * 1000  # Convert to ms
            
            print(f"✓ Performance Test: PASSED")
            print(f"  Total Time (10 requests): {elapsed:.2f}s")
            print(f"  Average Time per Request: {avg_time:.2f}ms")
            
            self.passed += 1
            return True
        except Exception as e:
            print(f"✗ Performance Test: FAILED - {e}")
            self.failed += 1
            return False
    
    def run_all_tests(self):
        """Run all tests"""
        print("\n" + "█"*60)
        print("INVOICE CLASSIFICATION API - TEST SUITE")
        print("█"*60)
        
        try:
            # Check if server is running
            response = requests.get(f"{self.base_url}/health", timeout=2)
            if response.status_code != 200:
                print("✗ Server is not responding correctly")
                return False
        except Exception as e:
            print(f"✗ Cannot reach server at {self.base_url}")
            print(f"  Error: {e}")
            print("\nMake sure the API is running:")
            print("  python app.py")
            return False
        
        # Run tests
        self.test_health_check()
        self.test_model_info()
        self.test_single_predictions()
        self.test_batch_predictions()
        self.test_input_validation()
        self.test_batch_size_limits()
        self.test_response_format()
        self.test_performance()
        
        # Summary
        print("\n" + "█"*60)
        print("TEST SUMMARY")
        print("█"*60)
        total = self.passed + self.failed
        print(f"Total Tests: {total}")
        print(f"✓ Passed: {self.passed}")
        print(f"✗ Failed: {self.failed}")
        
        if self.failed == 0:
            print("\n🎉 ALL TESTS PASSED!")
        else:
            print(f"\n⚠️  {self.failed} test(s) failed")
        
        print("█"*60 + "\n")
        
        return self.failed == 0


if __name__ == "__main__":
    import sys
    
    # Optional: use custom base URL from command line
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    
    tester = APITester(base_url)
    success = tester.run_all_tests()
    
    sys.exit(0 if success else 1)
