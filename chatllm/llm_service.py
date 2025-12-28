"""
Enhanced LLM service for more natural ERP conversations
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Tuple, List, Optional
import warnings
from dataclasses import dataclass, field
from .config import Config
from .performance_monitor import PerformanceMonitor

warnings.filterwarnings("ignore")

@dataclass
class QueryResult:
    query: str
    is_erp: bool
    reason: str
    confidence: float
    response: str
    tokens_used: int
    processing_time: float
    tokens_per_second: Optional[float] = None
    memory_usage_mb: Optional[float] = None
    usage_percent: Optional[float] = None
    error: Optional[str] = None
    
    def to_dict(self):
        """Convert to dictionary for API response"""
        result = {
            "query": self.query,
            "is_erp": self.is_erp,
            "reason": self.reason,
            "confidence": float(self.confidence),
            "response": self.response,
            "tokens_used": self.tokens_used,
            "processing_time_ms": round(self.processing_time * 1000, 2),
            "tokens_per_second": round(self.tokens_per_second, 2) if self.tokens_per_second else None,
            "memory_usage_mb": round(self.memory_usage_mb, 2) if self.memory_usage_mb else None,
            "usage_percent": round(self.usage_percent, 2) if self.usage_percent else None,
        }
        if self.error:
            result["error"] = self.error
        return result

class ERPLLMService:
    """Enhanced LLM service with flexible ERP context"""
    
    def __init__(self, use_cuda=False):
        print("🚀 Initializing Enhanced ERP LLM Service...")
        # Set to use Cuda if available
        self.use_cuda = use_cuda

        # Initialize performance monitoring FIRST
        self.monitor = PerformanceMonitor(log_file="llm_performance_logs.jsonl", use_cuda=use_cuda)

         # Setup device FIRST (before loading models)
        self.device = self._setup_device()
        print(f"📱 Using device: {self.device}")
        
        # Load embedding model for filtering
        print("📊 Loading embedding model for filtering...")
        self.embedder = SentenceTransformer(str(Config.MINILM_PATH))
        
        # Setup enhanced ERP filter
        self._setup_enhanced_erp_filter()
        
        # Load main LLM
        print(f"🧠 Loading {Config.MODEL_NAME} (4-bit quantized)...")
        self.tokenizer, self.model = self._load_quantized_model()
        
        # Conversation context
        self.conversation_history = []
        self.max_history = 5  # Keep last 5 exchanges
        
        print("✅ Enhanced ERP LLM Service Ready!")

    def _setup_device(self):
        if not self.use_cuda:
            print("⚙️  Forcing CPU usage as per config")
            return torch.device("cpu")
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ CUDA available: {gpu_name}")
            
            # Check GPU memory
            free_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"📊 GPU Memory: {free_memory:.1f} GB")
            
            return torch.device("cuda")
        else:
            print("⚠️  CUDA not available, falling back to CPU")
            return torch.device("cpu")
    
    def _setup_enhanced_erp_filter(self):
        """Setup flexible ERP filtering"""
        # Broad ERP categories with related terms
        self.erp_categories = Config.ERP_CATEGORIES
        
        # Flatten all keywords
        self.erp_keywords = set()
        for category, terms in self.erp_categories.items():
            self.erp_keywords.update(terms)
        
        # Semantic examples for better matching
        self.erp_examples = Config.ERP_EXAMPLES
        
        self.erp_embeddings = self.embedder.encode(self.erp_examples)
    
    def _load_quantized_model(self):
        """Load model with correct settings"""
        try:
            # Tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                str(Config.MAIN_MODEL_PATH),
                trust_remote_code=True
            )
            tokenizer.pad_token = tokenizer.eos_token
            
            use_quantization = self.use_cuda and torch.cuda.is_available()

            if use_quantization:
                # Quantization config for RTX 4070
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True
                )
            
                # Load model
                model = AutoModelForCausalLM.from_pretrained(
                    str(Config.MAIN_MODEL_PATH),
                    quantization_config=bnb_config,
                    dtype=torch.float32,
                    device_map="auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
            else:
                print("🔧 Loading full precision model for CPU")
                # Load regular model for CPU
                model = AutoModelForCausalLM.from_pretrained(
                    str(Config.MAIN_MODEL_PATH),
                    dtype=torch.float32,  # Use float32 for CPU
                    device_map=None,  # No device map for CPU
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
                
                # Move to CPU explicitly
                model = model.to("cpu")
                model.eval()
                
            # Warm up
            print("🔥 Warming up model...")
            warmup_text = "Hello"
            inputs = tokenizer(warmup_text, return_tensors="pt")
            
            # Move inputs to the correct device
            if use_quantization:
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            else:
                inputs = {k: v.to("cpu") for k, v in inputs.items()}


            with torch.no_grad():
                _ = model.generate(**inputs, max_length=20)
            
            return tokenizer, model
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def is_erp_related(self, query: str) -> Tuple[bool, str, float]:
        """Flexible ERP filtering with semantic understanding"""
        query_lower = query.lower()
        
        # Stage 1: Direct keyword matching
        found_keywords = []
        for category, terms in self.erp_categories.items():
            for term in terms:
                if term in query_lower:
                    found_keywords.append(f"{term} ({category})")
        
        if found_keywords:
            return True, f"ERP keywords: {', '.join(found_keywords[:3])}", 1.0
        
        # Stage 2: Semantic similarity
        query_embedding = self.embedder.encode([query])
        similarities = np.dot(self.erp_embeddings, query_embedding.T).flatten()
        max_sim = float(np.max(similarities))
        
        # Lower threshold for more flexibility
        if max_sim > 0.4:  # More permissive threshold
            best_match_idx = np.argmax(similarities)
            best_example = self.erp_examples[best_match_idx]
            return True, f"Similar to: '{best_example[:40]}...'", max_sim
        
        # Stage 3: Check for business/management terms (wider context)
        business_terms = Config.ERP_TERMS
        
        if any(term in query_lower for term in business_terms):
            return True, "Business/management related", 0.6
        
        return False, "Not ERP-related", max_sim
    
    def _build_conversation_context(self, query: str) -> str:
        """Build context from conversation history"""
        if not self.conversation_history:
            return ""
        
        context = "\nPrevious conversation:\n"
        for i, (user_msg, bot_msg) in enumerate(self.conversation_history[-self.max_history:], 1):
            context += f"User {i}: {user_msg}\n"
            context += f"Assistant {i}: {bot_msg}\n"
        
        context += f"\nCurrent query: {query}\n"
        return context
    
    def generate_response(self, query: str, max_tokens: int = None) -> str:
        """Generate natural ERP-focused response with context"""
        if max_tokens is None:
            max_tokens = Config.MAX_TOKENS
        
        try:
            # Build conversation context
            context = self._build_conversation_context(query)
            
            # Enhanced system prompt for natural conversation
            system_prompt = """You are a helpful ERP (Enterprise Resource Planning) assistant. 
You specialize in business operations and can discuss topics like:

1. **Inventory & Supply Chain**: Stock levels, warehouse management, logistics
2. **Sales & Customer Relations**: Orders, clients, pricing, customer service  
3. **Purchasing & Procurement**: Suppliers, vendors, buying, contracts
4. **Human Resources**: Employees, payroll, scheduling, training
5. **Finance & Accounting**: Budgets, expenses, invoices, financial reports
6. **Operations & Management**: Processes, efficiency, data analysis, business decisions

You speak naturally and conversationally. You can:
- Answer questions about business operations
- Explain ERP concepts in simple terms
- Provide advice on business processes
- Help with data interpretation and reporting
- Discuss best practices in business management

If asked about completely unrelated topics (sports, entertainment, politics, etc.), politely say:
"I focus on business and ERP topics. Is there something about inventory, sales, HR, or finance I can help with?"

Be friendly, professional, and helpful. Use examples when appropriate.

"""
            
            if context:
                full_prompt = system_prompt + context + "\nAssistant: "
            else:
                full_prompt = system_prompt + f"User: {query}\n\nAssistant: "
            
            # Tokenize
            inputs = self.tokenizer(
                full_prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=2048  # Increased for context
            )
            
            # Move inputs to the correct device
            if self.use_cuda:
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            else:
                inputs = {k: v.to("cpu") for k, v in inputs.items()}
            
            # Generate with device-aware settings
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=0.7,
                    top_p=0.9,
                    top_k=50,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    length_penalty=1.0,
                    # Add device-specific optimizations
                    no_repeat_ngram_size=3 if str(self.device) == "cpu" else None,
                )
            
            # Decode and clean
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response[len(full_prompt):].strip()
            
            # Clean up response
            response = self._clean_response(response)
            
            # Add to conversation history
            self._update_conversation_history(query, response)
            
            return response
            
        except torch.cuda.OutOfMemoryError:
            return "I need to clear some memory. Could you ask your question again?"
        except Exception as e:
            return f"I encountered an issue: {str(e)[:50]}"
    
    def _clean_response(self, response: str) -> str:
        """Clean up response for better readability"""
        # Remove repetitive phrases
        repetitive_phrases = [
            "As an AI assistant",
            "According to my knowledge",
            "Based on the information provided",
            "I'm sorry, I cannot",
        ]
        
        for phrase in repetitive_phrases:
            if phrase in response:
                response = response.split(phrase)[0]
        
        # Ensure response ends properly
        response = response.strip()
        if not response.endswith(('.', '!', '?')):
            response = response + '.'
        
        # Limit length
        if len(response) > 500:
            sentences = response.split('. ')
            response = '. '.join(sentences[:3]) + '.'
        
        return response
    
    def _update_conversation_history(self, query: str, response: str):
        """Update conversation history"""
        self.conversation_history.append((query, response))
        if len(self.conversation_history) > self.max_history:
            self.conversation_history.pop(0)
        
    def process_query(self, query: str) -> QueryResult:
        """Process query end-to-end with timing"""
        import time
        
        # Start performance monitoring
        context = self.monitor.start_request(query)
        start_time = time.time()
        
        try:
            # Check if ERP-related with more flexibility
            is_erp, reason, confidence = self.is_erp_related(query)
            
            if not is_erp:
                # More natural non-ERP response
                response = "I focus on business and ERP topics. Is there something about inventory, sales, HR, or finance I can help with?"
                tokens_used = len(self.tokenizer.encode(response))
                processing_time = time.time() - start_time
                
                # Capture performance metrics
                metrics = self.monitor.end_request(
                    context=context,
                    response=response,
                    token_count=tokens_used,
                    confidence=confidence,
                    is_erp=False
                )
                
                return QueryResult(
                    query=query,
                    is_erp=False,
                    reason=reason,
                    confidence=confidence,
                    response=response,
                    tokens_used=tokens_used,
                    processing_time=processing_time,
                    tokens_per_second=metrics.tokens_per_second,
                    memory_usage_mb=metrics.memory_usage_mb,
                    usage_percent=metrics.usage_percent
                )
            
            # Generate natural response
            response = self.generate_response(query)
            tokens_used = len(self.tokenizer.encode(response))
            processing_time = time.time() - start_time
            
            # Capture performance metrics
            metrics = self.monitor.end_request(
                context=context,
                response=response,
                token_count=tokens_used,
                confidence=confidence,
                is_erp=True
            )
            
            return QueryResult(
                query=query,
                is_erp=True,
                reason=reason,
                confidence=confidence,
                response=response,
                tokens_used=tokens_used,
                processing_time=metrics.processing_time,
                tokens_per_second=metrics.tokens_per_second,
                memory_usage_mb=metrics.memory_usage_mb,
                usage_percent=metrics.usage_percent
            )
        
        except Exception as e:
            # Handle errors and still log metrics
            error_response = f"Error processing query: {str(e)}"
            tokens_used = len(self.tokenizer.encode(error_response))
            processing_time = time.time() - start_time
            
            # Capture error metrics
            metrics = self.monitor.end_request(
                context=context,
                response=error_response,
                token_count=tokens_used,
                confidence=0,
                is_erp=False
            )
            
            return QueryResult(
                query=query,
                is_erp=False,
                reason="error",
                confidence=0,
                response=error_response,
                tokens_used=tokens_used,
                processing_time=metrics.processing_time,
                tokens_per_second=metrics.tokens_per_second,
                memory_usage_mb=metrics.memory_usage_mb,
                usage_percent=metrics.usage_percent,
                error=str(e)
            )

    def get_performance_stats(self, last_n: int = 100):
        """Get performance statistics using existing PerformanceMonitor"""
        return self.monitor.get_summary_stats(last_n)
# Singleton instance
_llm_service_instance = None

def get_llm_service(use_cuda=False) -> ERPLLMService:
    """Get or create LLM service instance"""
    global _llm_service_instance
    if _llm_service_instance is None:
        _llm_service_instance = ERPLLMService(use_cuda=use_cuda)
    return _llm_service_instance