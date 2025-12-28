import time
import psutil
import GPUtil
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import json
import statistics

@dataclass
class PerformanceMetrics:
    """Store performance metrics for a single request"""
    timestamp: str
    query: str
    response_length: int
    processing_time: float  # seconds
    token_count: Optional[int] = None
    tokens_per_second: Optional[float] = None
    memory_usage_mb: float = 0
    gpu_usage_percent: float = 0
    gpu_memory_mb: float = 0
    cpu_percent: float = 0
    confidence: float = 0
    is_erp: bool = False

class PerformanceMonitor:
    def __init__(self, log_file: str = "performance_logs.jsonl"):
        self.log_file = log_file
        self.metrics_history: List[PerformanceMetrics] = []
        self._initialize_gpu()
    
    def _initialize_gpu(self):
        """Initialize GPU monitoring if available"""
        self.has_gpu = False
        try:
            gpus = GPUtil.getGPUs()
            self.has_gpu = len(gpus) > 0
        except:
            self.has_gpu = False
    
    def start_request(self, query: str) -> dict:
        """Start timing a request and capture initial metrics"""
        return {
            'start_time': time.time(),
            'query': query,
            'process': psutil.Process(),
            'initial_cpu': psutil.cpu_percent(interval=None)
        }
    
    def end_request(self, context: dict, response: str, token_count: int = None, 
                   confidence: float = 0, is_erp: bool = False) -> PerformanceMetrics:
        """End timing and capture final metrics"""
        end_time = time.time()
        processing_time = end_time - context['start_time']
        
        # Get system metrics
        process = context['process']
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024
        
        cpu_percent = psutil.cpu_percent(interval=None)
        
        # Get GPU metrics if available
        gpu_usage = 0
        gpu_memory = 0
        
        if self.has_gpu:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]  # Assuming single GPU
                    gpu_usage = gpu.load * 100
                    gpu_memory = gpu.memoryUsed
            except:
                pass
        
        # Calculate tokens per second if token count is provided
        tokens_per_second = None
        if token_count and processing_time > 0:
            tokens_per_second = token_count / processing_time
        
        metrics = PerformanceMetrics(
            timestamp=datetime.now().isoformat(),
            query=context['query'][:100],  # Truncate for logging
            response_length=len(response),
            processing_time=processing_time,
            token_count=token_count,
            tokens_per_second=tokens_per_second,
            memory_usage_mb=memory_mb,
            gpu_usage_percent=gpu_usage,
            gpu_memory_mb=gpu_memory,
            cpu_percent=cpu_percent,
            confidence=confidence,
            is_erp=is_erp
        )
        
        # Save to history and log file
        self.metrics_history.append(metrics)
        self._log_metrics(metrics)
        
        return metrics
    
    def _log_metrics(self, metrics: PerformanceMetrics):
        """Log metrics to JSONL file"""
        try:
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(asdict(metrics)) + '\n')
        except:
            pass
    
    def get_summary_stats(self, last_n: int = 100) -> Dict:
        """Get summary statistics from recent requests"""
        if not self.metrics_history:
            return {}
        
        recent = self.metrics_history[-last_n:] if len(self.metrics_history) > last_n else self.metrics_history
        
        processing_times = [m.processing_time for m in recent]
        tokens_per_second = [m.tokens_per_second for m in recent if m.tokens_per_second]
        
        return {
            'total_requests': len(self.metrics_history),
            'recent_requests': len(recent),
            'avg_processing_time': statistics.mean(processing_times) if processing_times else 0,
            'min_processing_time': min(processing_times) if processing_times else 0,
            'max_processing_time': max(processing_times) if processing_times else 0,
            'avg_tokens_per_second': statistics.mean(tokens_per_second) if tokens_per_second else 0,
            'erp_query_percentage': sum(1 for m in recent if m.is_erp) / len(recent) * 100 if recent else 0,
            'avg_confidence': statistics.mean([m.confidence for m in recent]) if recent else 0,
            'avg_memory_mb': statistics.mean([m.memory_usage_mb for m in recent]) if recent else 0,
            'avg_gpu_usage': statistics.mean([m.gpu_usage_percent for m in recent]) if recent else 0,
        }