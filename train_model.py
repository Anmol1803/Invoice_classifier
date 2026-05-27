"""
================================================================================
HYBRID INVOICE EXPENSE CLASSIFICATION SYSTEM - COMPLETE IMPLEMENTATION
================================================================================

Version: 5.0 (Hybrid with Semantic Fallback)

ARCHITECTURE:
    PRIMARY MODEL: TF-IDF + Logistic Regression
    FALLBACK MODEL: SentenceTransformer (all-MiniLM-L6-v2)
    CONFIDENCE THRESHOLD: 0.75

FLOW:
    1. Input text -> TF-IDF classifier
    2. If confidence >= 0.75 -> Return TF-IDF result immediately
    3. If confidence < 0.75 -> Use SentenceTransformer semantic matching
    4. Return result with method indicator (tfidf or transformer_fallback)

SUPPORTED CATEGORIES:
    1. Logistics
    2. Travel
    3. Cloud/Software
    4. Utilities
    5. Office Supplies
    6. Inventory

================================================================================
"""

import pickle
import json
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
import logging
from functools import lru_cache
from fastapi import FastAPI, HTTPException
import os
from sentence_transformers import SentenceTransformer


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== CONFIGURATION ====================

CONFIG = {
    'categories': [
        'Logistics',
        'Travel',
        'Cloud/Software',
        'Utilities',
        'Office Supplies',
        'Inventory'
    ],
    'max_features': 5000,
    'ngram_range': (1, 3),
    'max_iter': 3000,
    'random_state': 42,
    'test_size': 0.2,
    'classifier': {
        'solver': 'lbfgs',
        'class_weight': 'balanced',
        'C': 2.0
    },
    'transformer': {
        'model_name': 'all-MiniLM-L6-v2',
        'confidence_threshold': 0.65,
        'unknown_threshold': 0.60
    }
}

# ==================== SEMANTIC CATEGORY PROFILES ====================
# Rich, contextual profiles instead of isolated keywords
# Encodes real semantic meaning and relationships

CATEGORY_PROFILES = {
    "Logistics": """
logistic expense
logistics expense
logistic cost
logistics charge
transport expense
transport cost
vehicle expense
fleet expense
road transport expense
delivery expense
shipping expense
freight expense
cargo expense
fuel expense
parking expense
road tax payment
commercial vehicle expense
fleet liability expense
transport insurance
vehicle insurance premium
fleet maintenance service
truck repair and servicing
fuel expense reimbursement
road tax and registration
cargo insurance coverage
warehouse transport operations
delivery vehicle servicing
dispatch center operations
freight handling service
shipping and logistics charges
commercial fleet operations
transport asset maintenance
delivery van fuel costs
vehicle maintenance invoice
warehouse storage and logistics
freight forwarding services
customs clearance and brokerage
port handling charges
insurance for goods in transit
reverse logistics service
last-mile delivery partner
3PL warehouse management
supply chain logistics
distribution network operations
""",
    
    "Travel": """
hotel stay and accommodation
flight ticket and airfare
airport transfer service
lodging reimbursement claim
conference accommodation package
business travel expense
visa processing fee
airfare payment invoice
hotel room booking charge
international travel arrangement
accommodation deposit payment
travel insurance premium
rental car service
train ticket purchase
business trip allowance
multi-city hotel booking
travel agency service fee
parking fee during business trip
meal expense during travel
""",
    
    "Inventory": """
raw material procurement order
warehouse stock replenishment
inventory management service
component supplier invoice
goods inspection and testing
supplier payment invoice
buffer stock maintenance
inventory obsolescence writeoff
slow-moving inventory disposal
stock audit and reconciliation
vendor-managed inventory program
just-in-time inventory delivery
safety stock maintenance
raw material consumption
work in progress inventory
finished goods storage
inventory shortage adjustment
material receipt processing
procurement order documentation
supplier quality assurance
""",
    
    "Cloud/Software": """
AWS monthly hosting bill
Azure subscription charge
API usage and fees
SaaS platform subscription
software license renewal
cloud computing service
server infrastructure rental
subscription payment invoice
software as a service
cloud platform charge
managed service provider
online subscription renewal
application hosting fee
database cloud service
backup and disaster recovery
monitoring service subscription
analytics platform subscription
data warehouse service
email service API
payment gateway subscription
""",
    
    "Utilities": """
electricity bill monthly
water supply charges
natural gas bill payment
telecom service subscription
internet service provider bill
telephone landline charge
broadband internet service
mobile phone plan payment
network connectivity service
power supply invoice
utility bill adjustment
connection transfer fee
meter reading service
wireless hotspot device plan
fiber optic installation
sewage treatment charge
waste disposal service
energy audit service
power backup diesel expense
generator fuel cost
""",
    
    "Office Supplies": """
printer ink and toner cartridge
stationery purchase order
office furniture purchase
paper supplies bulk order
desk accessories and organizer
filing cabinet for storage
notebook and notepad supplies
ballpoint pen set purchase
highlighter and marker collection
post-it notes and sticky pads
envelopes and mailing supplies
stapler and staple box
paper clips and binder clips
copy paper A4 bulk
label sticker sheets
office cleaning supplies
desk cleaning wipes
surface sanitizer and disinfectant
ergonomic chair purchase
standing desk converter
monitor stands and laptop stand
keyboard and mouse accessories
whiteboard markers and supplies
correction tape and fluid
mechanical pencil and leads
binding supplies and comb binding
tape and adhesive products
storage boxes and filing system
custom printed stationery
"""
}

# ==================== SYNONYMS FOR SYNTHETIC DATA GENERATION ====================

SYNONYMS = {
    "Logistics": [
        "transport", "fleet", "delivery", "vehicle", "cargo",
        "shipping", "freight", "courier", "warehouse", "dispatch",
        "haulage", "distribution","logistic","logistics","transport","fleet","delivery","vehicle","cargo","shipping","freight","warehouse","dispatch","haulage","distribution","fuel","parking","road tax","truck repair","insurance"

    ],
    "Travel": [
        "trip", "journey", "lodging", "commute", "tour",
        "stay", "accommodation", "airfare", "transit", "hotel",
        "ticket"
    ],
    "Cloud/Software": [
        "hosting", "subscription", "license", "compute", "cloud",
        "api", "saas", "platform", "server", "infrastructure",
        "software"
    ],
    "Utilities": [
        "electricity", "energy", "power", "telecom", "internet",
        "water", "gas", "utility", "network", "connectivity"
    ],
    "Office Supplies": [
        "stationery", "paper", "printer", "desk", "office",
        "writing", "supplies", "furniture", "binder", "notebook"
    ],
    "Inventory": [
        "stock", "procurement", "materials", "warehouse", "goods",
        "components", "inventory", "supplies", "replenishment", "raw materials"
    ]
}

TEMPLATES = [
    "{} expense",
    "{} invoice",
    "{} charges",
    "{} payment",
    "{} fee",
    "{} renewal",
    "{} maintenance",
    "{} insurance",
    "{} purchase",
    "{} procurement"
]

# ==================== BASE TRAINING DATA ====================

BASE_TRAINING_DATA = {
    "Logistics": [
        "Blue Dart courier charges for warehouse delivery",
        "FedEx shipping fees for office supplies",
        "DHL international shipping cost",
        "Amazon freight charges",
        "Local courier pickup and drop service",
        "Speed post delivery charge",
        "Parcel delivery service",
        "Express delivery charges",
        "3PL warehouse storage fees monthly",
        "Third-party logistics provider monthly invoice",
        "Warehouse rent and maintenance",
        "Cold chain logistics for perishables",
        "Contract warehousing agreement",
        "Dedicated warehouse management services",
        "Warehouse management physical operations",
        "Inventory picking and packing services",
        "Courier service for fragile items delivery",
        "Shipping and handling charges for orders",
        "Express overnight delivery charges",
        "Same-day delivery service fees",
        "Bulk shipment consolidation fees",
        "LTL Less Than Truckload shipping",
        "Hazardous material handling surcharge",
        "Reverse logistics and recovery service",
        "Freight forwarding services international",
        "Cross-border logistics and customs clearance",
        "Customs brokerage fees",
        "Port handling and dock charges",
        "Insurance for goods in transit",
        "Packaging and labeling service charges",
        "Goods handling and movement labor",
        "Fleet maintenance and fuel charges",
        "Vehicle lease for logistics operations",
        "Transportation charges for goods movement",
        "Last-mile delivery partner fees",
        "Air freight charges for urgent shipment",
        "Returns processing and RMA management",
        "Sea freight container booking",
        "Rail freight transportation service",
        "Dedicated logistics partner retainer",
        "Multi-destination shipment with insurance",
        "Cross-dock warehousing and transshipment",
        "White-glove delivery with installation",
        "Temperature-controlled storage facility",
        "Emergency 24-hour delivery surcharge for parts",
        "Complex supply chain setup for automotive",
        "International multi-leg logistics coordination",
        "Supply chain consulting and optimization",
        "Specialized handling for pharmaceutical shipment",
        "Global distribution network setup",
        "Truck GPS tracking device monthly fee",
        "Shipping label printing hardware",
        "Warehouse forklift maintenance",
        "vehicle insurance premium",
        "truck insurance payment",
        "fleet insurance expense",
        "delivery van maintenance",
        "commercial vehicle tax",
        "driver reimbursement",
        "fuel allowance",
        "vehicle/fleet/logistic diesel expense",
        "vehicle servicing invoice",
        "transport permit renewal",
        "fleet registration fee",
        "cargo insurance premium",
        "logistics equipment rental",
        "warehouse forklift rental",
        "commercial fleet liability",
        "cargo damage recovery",
        "transport asset repair",
        "delivery vehicle repair"
    ],
    "Travel": [
        "Hotel booking for team offsite",
        "Flight ticket for business trip",
        "Airport taxi service charge",
        "Conference accommodation and meals",
        "Visa processing fee for international travel",
        "Hotel room reservation charge",
        "Airline ticket booking fee",
        "Airport transfer service",
        "Accommodation expense reimbursement",
        "Travel insurance premium",
        "Business trip lodging expense",
        "Air travel fare payment",
        "Train ticket for commute",
        "Rental car for business trip",
        "Hotel night stay invoice",
        "Conference registration with accommodation",
        "Travel per diem allowance",
        "Luggage handling service",
        "Airport lounge membership",
        "Travel visa application",
        "Hotel deposits and advance payments",
        "Multi-city hotel booking package",
        "Travel arrangement agency fee",
        "Parking fee during business trip",
        "Toll charges during travel",
        "Car rental insurance premium",
        "Accommodation cancellation fee",
        "Travel delay reimbursement",
        "Meals during business travel",
        "Hotel room upgrade charge",
        "Travel booking confirmation",
        "Commute allowance reimbursement",
        "Trip reimbursement",
        "lodging payment",
        "stay charges",
        "journey expense",
        "travel allowance"
    ],
    "Cloud/Software": [
        "OpenAI API invoice",
        "LLM API billing",
        "GPT API usage",
        "embedding API credits",
        "AI inference charges",
        "token usage invoice",
        "Anthropic API credits",
        "Gemini API subscription",
        "inventory software subscription",
        "inventory tracking platform",
        "warehouse management SaaS",
        "inventory analytics software",
        "stock monitoring dashboard",
        "AWS monthly cloud hosting bill",
        "Azure subscription monthly charge",
        "Office 365 enterprise license",
        "Salesforce CRM annual subscription",
        "Slack premium plan monthly",
        "Jira software license renewal",
        "GitHub enterprise account",
        "Google Cloud Platform billing",
        "AWS EC2 monthly hosting bill",
        "Heroku app hosting charges",
        "Twilio API usage charges",
        "SendGrid email service API",
        "Firebase database hosting",
        "Datadog monitoring service",
        "New Relic APM license",
        "PagerDuty incident management",
        "Stripe payment gateway fee",
        "Auth0 identity platform",
        "Tableau business intelligence license",
        "MongoDB cloud database",
        "Redis cloud cache subscription",
        "Elastic Cloud hosting",
        "Jenkins CI/CD infrastructure",
        "GitLab premium plan",
        "Docker registry subscription",
        "Kubernetes cluster management",
        "Apache Spark cloud processing",
        "Jupyter notebook hosting",
        "Machine learning model API",
        "Data warehouse subscription",
        "ETL tool license",
        "Business intelligence dashboard",
        "Analytics platform subscription",
        "Log aggregation service",
        "CDN content delivery network",
        "DNS management service",
        "SSL certificate renewal",
        "API management platform",
        "Microservices framework license",
        "Cloud storage subscription",
        "Backup and disaster recovery",
        "Video streaming platform",
        "Music streaming subscription",
        "Design tool subscription Figma",
        "Project management software license",
        "Document collaboration tool",
        "Communication platform license",
        "Cybersecurity software subscription",
        "VPN service annual fee"
    ],
    "Utilities": [
        "Electricity bill monthly",
        "Water supply charges",
        "Natural gas bill",
        "Internet service provider bill",
        "Telephone landline bill",
        "Mobile phone plan charges",
        "Broadband service charges",
        "WiFi hotspot device plan",
        "Electricity meter installation",
        "Water meter reading and charges",
        "Gas cylinder refill charges",
        "Power backup diesel charges",
        "Generator fuel cost",
        "UPS battery replacement",
        "Solar panel maintenance",
        "Sewage treatment charges",
        "Waste disposal service fee",
        "Rainwater harvesting system",
        "Air conditioning maintenance",
        "HVAC system service",
        "Fire safety system charges",
        "Security system monitoring",
        "CCTV maintenance contract",
        "Street light charges",
        "Energy audit and consultation",
        "Utility bill adjustment charges",
        "Connection transfer fee",
        "Meter reading service",
        "Utility deposit refund",
        "Power outage compensation",
        "Connectivity service upgrade",
        "Network bandwidth charges",
        "Telecom infrastructure rent",
        "Fiber optic installation",
        "5G network connectivity",
        "Satellite internet service",
        "Leased line charges",
        "Data connectivity charges",
        "Mobile data plan",
        "International roaming charges",
        "Utility infrastructure sharing",
        "Joint utility cost sharing"
    ],
    "Office Supplies": [
        "Office stationery and paper ream purchase",
        "Pen and pencil set purchase bulk order",
        "Notebook and notepad supplies",
        "Highlighter and marker pens collection",
        "Post-it notes and sticky pads assorted",
        "Envelopes and mailing supplies",
        "Stapler and staple boxes",
        "Paper clips and binder clips set",
        "Copy paper A4 bulk purchase",
        "Thermal paper rolls for receipts",
        "Graph paper and specialty paper",
        "Cardstock and heavy weight paper",
        "Index cards and filing cards",
        "Tissue paper and napkins bulk",
        "Kraft paper and wrapping materials",
        "Label sticker sheets and rolls",
        "Printer ink and toner cartridges",
        "Ink cartridge replacement pack",
        "Laser toner for office printer",
        "Sublimation ink for printers",
        "Print head cleaning supplies",
        "Paper jam prevention supplies",
        "Printer cleaning kit and maintenance",
        "Printer drum and fuser unit",
        "Desk organizer and accessories",
        "Filing cabinet for office storage",
        "Document folders and organizers",
        "Desk dividers and partitions",
        "Storage boxes and filing systems",
        "Label maker and label tape",
        "Paper shredder machine",
        "Vertical file organizer stand",
        "Desk lamp and LED lighting",
        "Ergonomic chair purchase",
        "Standing desk converter",
        "Desk accessories and cable management",
        "Monitor stands and laptop stands",
        "Keyboard and mouse accessories",
        "Whiteboard markers and supplies",
        "Permanent markers collection set",
        "Correction fluid and tape",
        "Pencil sharpener electric",
        "Eraser and correction supplies",
        "Calligraphy pen set",
        "Ballpoint pen refills",
        "Highlighter marker assortment",
        "Mechanical pencil and leads",
        "Binding supplies and comb binding",
        "Stapling and fastening supplies",
        "Tape and adhesive products",
        "Desk tape dispenser",
        "Hole punch and binding machine",
        "Rubber bands and elastic bands",
        "Double-sided tape and masking tape",
        "Mounting tack and adhesive putty",
        "Office cleaning supplies bulk",
        "Desk cleaning wipes and spray",
        "Microfiber cloths for equipment",
        "Floor cleaning supplies",
        "Surface sanitizer and disinfectant",
        "Waste bin liners and trash bags",
        "Furniture polish and cleaner",
        "Air freshener and odor control",
        "Complete office setup stationery for new department",
        "Emergency bulk stationery for special project",
        "Eco-friendly recycled paper transition",
        "Custom printed stationery with branding",
        "stationery expense",
        "workspace consumables",
        "desk accessories",
        "office material purchase",
        "administrative supplies",
        "writing supplies"
    ],
    "Inventory": [
        "Raw material procurement from supplier",
        "Bulk inventory stock purchase",
        "Warehouse inventory replenishment",
        "Component supplier invoice",
        "Goods received from vendor",
        "Inventory management system",
        "Stock audit and reconciliation",
        "Inventory valuation service",
        "Warehouse inventory count",
        "Supply chain inventory planning",
        "Just-in-time inventory delivery",
        "Safety stock maintenance cost",
        "Inventory obsolescence writeoff",
        "Slow-moving inventory disposal",
        "Dead stock clearance sale",
        "Inventory shortage allowance",
        "Inventory insurance coverage",
        "Barcode and labeling service",
        "RFID tag implementation cost",
        "Stock rotation labor cost",
        "Warehouse layout optimization",
        "Inventory quality assurance",
        "Goods inspection service",
        "Supply chain resilience planning",
        "Multi-source inventory strategy",
        "Inventory consolidation service",
        "Vendor-managed inventory program",
        "Third-party inventory management",
        "Raw material consumption report",
        "Work in progress inventory",
        "Finished goods stock holding",
        "Inventory write-off for damage",
        "Goods received note processing",
        "Material receipt authorization",
        "Procurement order documentation",
        "Supplier quality assurance",
        "Material specification change",
        "Inventory balance adjustment",
        "Stock transfer between warehouses",
        "Consignment inventory arrangement",
        "Drop-shipping arrangement",
        "Inventory financing service",
        "Supply chain visibility tool",
        "Demand forecasting service",
        "Inventory optimization consultation",
        "Goods packaging and storage",
        "Inventory buffer stock",
        "Emergency stock procurement"
    ]
}

# ==================== SYNTHETIC DATA GENERATION ====================

def generate_synthetic_samples(category: str, count: int = 5) -> List[str]:
    """Generate synthetic training samples using templates and synonyms"""
    if category not in SYNONYMS:
        return []
    
    synthetic_samples = []
    synonyms = SYNONYMS[category]
    
    for synonym in synonyms[:count]:
        for template in TEMPLATES[:5]:
            synthetic_samples.append(template.format(synonym))
    
    return synthetic_samples

# ==================== DATA PREPARATION ====================

def prepare_data() -> Tuple[List[str], List[str]]:
    """Prepare training data with synthetic samples and deduplication"""
    
    logger.info("\n" + "="*60)
    logger.info("DATA PREPARATION PHASE")
    logger.info("="*60)
    
    TRAINING_DATA = {}
    
    for category in CONFIG['categories']:
        base_samples = BASE_TRAINING_DATA.get(category, [])
        synthetic_samples = generate_synthetic_samples(category)
        all_samples = base_samples + synthetic_samples
        
        unique_samples = list(set(all_samples))
        TRAINING_DATA[category] = unique_samples
        
        logger.info(f"\n{category}:")
        logger.info(f"  Base samples: {len(base_samples)}")
        logger.info(f"  Synthetic samples: {len(synthetic_samples)}")
        logger.info(f"  Unique total: {len(unique_samples)}")
    
    texts = []
    labels = []
    
    for category in CONFIG['categories']:
        samples = TRAINING_DATA[category]
        texts.extend(samples)
        labels.extend([category] * len(samples))
    
    logger.info(f"\nTotal training samples: {len(texts)}")
    logger.info(f"Categories: {CONFIG['categories']}")
    
    total_samples = sum(len(samples) for samples in TRAINING_DATA.values())
    logger.info(f"\n✓ Dataset successfully loaded with {total_samples} total samples (duplicates removed)")
    
    return texts, labels

# ==================== MODEL TRAINING ====================

def train_tfidf_model(texts: List[str], labels: List[str]) -> Tuple:
    """Train TF-IDF + Logistic Regression primary model"""
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING PHASE - PRIMARY MODEL (TF-IDF + Logistic Regression)")
    logger.info("="*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_state'],
        stratify=labels
    )
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Test samples: {len(X_test)}")
    
    logger.info("\nVectorizing text...")
    vectorizer = TfidfVectorizer(
        max_features=CONFIG['max_features'],
        ngram_range=CONFIG['ngram_range'],
        lowercase=True,
        stop_words='english',
        sublinear_tf=True,
        strip_accents='unicode',
        min_df=1,
        max_df=0.95
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    logger.info(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")
    
    logger.info("\nTraining Logistic Regression classifier...")
    classifier = LogisticRegression(
        max_iter=CONFIG['max_iter'],
        random_state=CONFIG['random_state'],
        solver=CONFIG['classifier']['solver'],
        class_weight=CONFIG['classifier']['class_weight'],
        C=CONFIG['classifier']['C']
    )
    
    classifier.fit(X_train_vec, y_train)
    logger.info("✓ Training complete")
    
    return vectorizer, classifier, X_train, X_test, X_train_vec, X_test_vec, y_train, y_test

# ==================== TRANSFORMER EMBEDDINGS ====================

def create_semantic_embeddings() -> Dict[str, np.ndarray]:
    """Create semantic embeddings for category profiles using SentenceTransformer"""
    
    logger.info("\n" + "="*60)
    logger.info("INITIALIZING TRANSFORMER - Creating Semantic Embeddings")
    logger.info("="*60)
    
    try:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading SentenceTransformer model: {CONFIG['transformer']['model_name']}")
        model = SentenceTransformer(CONFIG['transformer']['model_name'])
    except ImportError:
        logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")
        logger.warning("Proceeding with TF-IDF only mode...")
        return {}
    
    category_embeddings = {}
    
    for category, profile_text in CATEGORY_PROFILES.items():
        logger.info(f"\nEncoding {category} semantic profile...")
        # Encode the entire contextual profile as a single embedding
        embedding = model.encode(profile_text.strip(), convert_to_numpy=True)
        category_embeddings[category] = embedding
        logger.info(f"  ✓ {category} embedding shape: {embedding.shape}")
        logger.info(f"    Profile preview: {profile_text[:100].strip()}...")
    
    logger.info("\n✓ Semantic embeddings created successfully (full context profiles)")
    return category_embeddings

# ==================== MODEL EVALUATION ====================

def evaluate_model(classifier, X_train, X_train_vec, y_train, X_test_vec, y_test) -> Tuple[float, float]:
    """Evaluate model using test set and cross-validation"""
    
    logger.info("\n" + "="*60)
    logger.info("EVALUATION PHASE - PRIMARY MODEL")
    logger.info("="*60)
    
    # Use X_test_vec (vectorized) not raw text
    y_pred = classifier.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"\nHold-out Test Accuracy: {accuracy:.4f}")
    
    logger.info("\nPerforming 5-fold cross-validation on training set...")
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=CONFIG["max_features"],
                ngram_range=CONFIG["ngram_range"],
                lowercase=True,
                stop_words="english",
                sublinear_tf=True,
                strip_accents="unicode",
                min_df=1,
                max_df=0.95
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=CONFIG["max_iter"],
                random_state=CONFIG["random_state"],
                solver=CONFIG["classifier"]["solver"],
                class_weight=CONFIG["classifier"]["class_weight"],
                C=CONFIG["classifier"]["C"]
            )
        )
    ])

    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")
    
    logger.info(f"Cross-validation scores: {cv_scores}")
    logger.info(f"CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    logger.info("\nClassification Report (hold-out test set):")
    logger.info(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    logger.info("\nConfusion Matrix (hold-out test set):")
    logger.info(cm)
    
    return accuracy, cv_scores.mean()

# ==================== MODEL SAVING ====================

def save_models(vectorizer, classifier, category_embeddings, accuracy, cv_mean_accuracy):
    """Save all models and configuration"""
    
    logger.info("\n" + "="*60)
    logger.info("SAVING PHASE - All Models and Configurations")
    logger.info("="*60)
    
    model_dir = Path(__file__).parent / "models"
    model_dir.mkdir(exist_ok=True)
    logger.info(f"Model directory: {model_dir}")
    
    # Save vectorizer
    vectorizer_path = model_dir / "vectorizer.pkl"
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    logger.info(f"✓ TF-IDF Vectorizer saved: {vectorizer_path}")
    
    # Save classifier
    classifier_path = model_dir / "classifier.pkl"
    with open(classifier_path, 'wb') as f:
        pickle.dump(classifier, f)
    logger.info(f"✓ Logistic Regression Classifier saved: {classifier_path}")
    
    # Save category embeddings
    if category_embeddings:
        embeddings_path = model_dir / "category_embeddings.pkl"
        with open(embeddings_path, 'wb') as f:
            pickle.dump(category_embeddings, f)
        logger.info(f"✓ Category Embeddings saved: {embeddings_path}")
    
    # Save configuration
    config = CONFIG.copy()
    config['accuracy'] = round(float(accuracy), 4)
    config['cv_mean_accuracy'] = round(float(cv_mean_accuracy), 4)
    config['transformer_available'] = bool(category_embeddings)
    config['category_profiles'] = {k: v[:100] + "..." for k, v in CATEGORY_PROFILES.items()}
    
    config_path = model_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    logger.info(f"✓ Configuration saved: {config_path}")
    
    logger.info("\n" + "="*60)
    logger.info("All files saved successfully!")
    logger.info("="*60)

# ==================== PREDICTION (HYBRID MODE) ====================


class HybridInvoiceClassifier:

    def __init__(
        self,
        model_dir="models"
    ):

        self.model_dir = Path(
            model_dir
        )

        self.vectorizer = None
        self.classifier = None
        self.category_embeddings = None
        self.transformer_model = None
        self.config = None

        self.threshold = 0.65

        self._load_models()

    def _load_models(self):

        config_path = (
            self.model_dir
            / "config.json"
        )

        if config_path.exists():

            with open(
                config_path,
                "r"
            ) as f:

                self.config = json.load(f)

        with open(
            self.model_dir /
            "vectorizer.pkl",
            "rb"
        ) as f:

            self.vectorizer = pickle.load(
                f
            )

        with open(
            self.model_dir /
            "classifier.pkl",
            "rb"
        ) as f:

            self.classifier = pickle.load(
                f
            )

        embedding_path = (
            self.model_dir
            /
            "category_embeddings.pkl"
        )

        if embedding_path.exists():

            with open(
                embedding_path,
                "rb"
            ) as f:

                self.category_embeddings = (
                    pickle.load(f)
                )

            self._initialize_transformer()

    def _initialize_transformer(
        self
    ):

        model_name = (
            self.config
            .get(
                "transformer",
                {}
            )
            .get(
                "model_name",
                "all-MiniLM-L6-v2"
            )
        )

        self.transformer_model = (
            SentenceTransformer(
                model_name
            )
        )

    @lru_cache(maxsize=1000)
    def cached_encode(
        self,
        text
    ):

        return (
            self.transformer_model
            .encode(
                text,
                convert_to_numpy=True
            )
        )

    def predict_tfidf(
        self,
        text
    ):

        X = self.vectorizer.transform(
            [text]
        )

        pred = self.classifier.predict(
            X
        )[0]

        probs = (
            self.classifier
            .predict_proba(X)[0]
        )

        conf = max(probs)

        return pred, conf

    def predict_transformer(
        self,
        text
    ):

        text_emb = self.cached_encode(
            text
        )

        sims = {}

        for cat, emb in (
            self.category_embeddings.items()
        ):

            score = np.dot(
                text_emb,
                emb
            ) / (

                np.linalg.norm(
                    text_emb
                )

                *

                np.linalg.norm(
                    emb
                )

                + 1e-8
            )

            sims[cat] = score

        ranked = sorted(
            sims.items(),
            key=lambda x: x[1],
            reverse=True
        )

        best_cat = ranked[0][0]

        best_score = ranked[0][1]

        conf = float(
            best_score
        )

        alternatives = [
        
            {
                "category": c,
        
                "score":
                round(
                    float(s),
                    4
                )
        
            }
        
            for c, s in ranked[1:3]
        
        ]

        return (
            best_cat,
            conf,
            {
                "top_alternatives":
                alternatives
            }
        )

    def predict(
        self,
        text
    ):

        tfidf_cat, tfidf_conf = (
            self.predict_tfidf(
                text
            )
        )

        threshold = 0.65
        unknown = 0.30

        if tfidf_conf >= threshold:

            return {
                "category":
                tfidf_cat,

                "confidence":
                round(
                    tfidf_conf,
                    4
                ),

                "method":
                "tfidf"
            }

        cat, conf, alt = (
            self.predict_transformer(
                text
            )
        )

        print("\nINPUT:", text)
        print("TFIDF:", tfidf_cat, tfidf_conf)
        print("TRANSFORMER:", cat, conf)

        if conf < unknown:

            return {

                "category":
                "Unknown",

                "confidence":
                round(
                    conf,
                    4
                ),

                "alternatives":
                alt[
                    "top_alternatives"
                ],

                "method":
                "fallback_unknown"

            }

        return {

            "category":
            cat,

            "confidence":
            round(
                conf,
                4
            ),

            "alternatives":
            alt[
                "top_alternatives"
            ],

            "method":
            "transformer_fallback"

        }  


# ==================== MAIN TRAINING PIPELINE ====================

def main():
    """Complete hybrid classification system training pipeline"""
    
    logger.info("\n" + "="*80)
    logger.info("HYBRID INVOICE EXPENSE CLASSIFICATION SYSTEM - TRAINING v5.0")
    logger.info("Primary: TF-IDF + Logistic Regression | Fallback: SentenceTransformer")
    logger.info("="*80)
    
    # Phase 1: Data preparation
    texts, labels = prepare_data()
    
    # Phase 2: Train primary model (TF-IDF)
    vectorizer, classifier, X_train, X_test, X_train_vec, X_test_vec, y_train, y_test = train_tfidf_model(texts, labels)
    
    # Phase 3: Evaluate primary model
    accuracy, cv_mean_accuracy = evaluate_model(
        classifier,
        X_train,
        X_train_vec,
        y_train,
        X_test_vec,
        y_test
    )
    
    # Phase 4: Create semantic embeddings for fallback
    category_embeddings = create_semantic_embeddings()
    
    # Phase 5: Save all models
    save_models(vectorizer, classifier, category_embeddings, accuracy, cv_mean_accuracy)
    
    # Phase 6: Test hybrid system
    logger.info("\n" + "="*60)
    logger.info("TESTING HYBRID CLASSIFIER - Including Edge Cases")
    logger.info("="*60)
    
    test_classifier = HybridInvoiceClassifier()
    
    test_cases = [
        # Clear cases (high confidence TF-IDF)
        ("AWS EC2 monthly hosting bill", "Cloud/Software - Direct match"),
        ("Blue Dart courier charges for warehouse delivery", "Logistics - Direct match"),
        ("Printer ink and toner cartridges", "Office Supplies - Direct match"),
        
        # Semantic variation (low TF-IDF, needs transformer)
        ("commercial fleet liability insurance", "Logistics - Semantic variation"),
        ("cargo damage recovery", "Logistics - Semantic edge case"),
        ("transport asset repair", "Logistics - Synonym variation"),
        
        # Ambiguous/Unknown cases
        ("legal compliance audit fee", "Unknown - Edge case"),
        ("office furniture for staff", "Office Supplies - Similar to Inventory"),
    ]
    
    for test_text, description in test_cases:
        result = test_classifier.predict(test_text)
        logger.info(f"\n{description}")
        logger.info(f"Input: '{test_text}'")
        logger.info(f"Result: Category={result['category']}, Confidence={result['confidence']}, Method={result['method']}")
        if 'alternatives' in result and result['alternatives']:
            logger.info(f"Alternatives: {result['alternatives']}")
    
    logger.info("\n" + "="*80)
    logger.info("✓ TRAINING COMPLETE - HYBRID SYSTEM READY FOR DEPLOYMENT")
    logger.info("="*80)

if __name__ == "__main__":
    main()