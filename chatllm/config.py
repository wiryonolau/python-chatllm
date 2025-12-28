import torch
from pathlib import Path

class Config:
    # Model paths
    BASE_DIR = Path(__file__).parent
    MODELS_DIR = BASE_DIR / "models"
    MAIN_MODEL_PATH = MODELS_DIR / "phi-2"  # or "tinyllama"
    MINILM_PATH = MODELS_DIR / "minilm"
    
    # Hardware
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    
    # Model settings - More flexible for conversation
    MODEL_NAME = "Phi-2"
    MAX_TOKENS = 300  # Slightly longer responses
    TEMPERATURE = 0.7  # Higher for more natural conversation
    TOP_P = 0.9
    TOP_K = 50
    REPETITION_PENALTY = 1.1
    
    # Server
    HOST = "127.0.0.1"
    PORT = 8080
    
    # Conversation settings
    MAX_HISTORY = 5
    
    # Filtering (more permissive)
    SIMILARITY_THRESHOLD = 0.4  # Lower threshold

    # ERP related keywords
    ERP_CATEGORIES = {
        'inventory': [
            'stock', 'inventory', 'quantity', 'warehouse', 'items', 'product',
            'goods', 'materials', 'supplies', 'storage', 'shelves', 'rack',
            'stockroom', 'depot', 'merchandise', 'assets', 'equipment'
        ],
        'sales': [
            'sales', 'order', 'customer', 'invoice', 'revenue', 'client',
            'buyer', 'purchase', 'transaction', 'deal', 'contract', 'agreement',
            'quote', 'estimate', 'proposal', 'negotiation', 'discount'
        ],
        'purchase': [
            'purchase', 'supplier', 'vendor', 'procurement', 'buy', 'po',
            'acquisition', 'sourcing', 'supply', 'vendor', 'contractor',
            'provider', 'seller', 'wholesaler', 'distributor'
        ],
        'hr': [
            'employee', 'staff', 'salary', 'attendance', 'leave', 'hr',
            'human resources', 'personnel', 'worker', 'team', 'crew',
            'payroll', 'benefits', 'hiring', 'recruitment', 'training'
        ],
        'finance': [
            'finance', 'payment', 'tax', 'cost', 'price', 'budget',
            'accounting', 'expense', 'revenue', 'profit', 'loss',
            'financial', 'billing', 'invoice', 'receipt', 'statement'
        ],
        'operations': [
            'operations', 'process', 'workflow', 'efficiency', 'productivity',
            'performance', 'metrics', 'kpi', 'dashboard', 'report',
            'analytics', 'data', 'statistics', 'trends', 'insights'
        ]
    }

    ERP_TERMS = [
        'business', 'company', 'organization', 'management', 'team',
        'project', 'operation', 'strategy', 'planning', 'decision',
        'analysis', 'report', 'data', 'information', 'system'
    ]

    ERP_EXAMPLES = [
         # Inventory questions
        "How much stock do we have of laptops?",
        "What products need to be reordered?",
        "Check warehouse capacity",
        "What's our current inventory value?",
        
        # Sales questions  
        "Show me yesterday's sales figures",
        "Which customers made purchases this month?",
        "Generate a sales report for Q1",
        "What are our top-selling products?",
        
        # Purchase questions
        "What suppliers do we work with?",
        "Show pending purchase orders",
        "Check delivery status from vendor",
        "What materials need to be ordered?",
        
        # HR questions
        "How many employees are on leave today?",
        "What's the staff schedule for next week?",
        "Generate payroll report",
        "Who needs performance reviews?",
        
        # Finance questions
        "What invoices are due this week?",
        "Show monthly expenses report",
        "What's our current cash flow?",
        "Generate profit and loss statement",
        
        # Operations questions
        "How efficient is our production line?",
        "What's our order fulfillment time?",
        "Show process bottlenecks",
        "Generate operational metrics dashboard"
    ]
    
    @classmethod
    def ensure_dirs(cls):
        cls.MODELS_DIR.mkdir(exist_ok=True)

Config.ensure_dirs()