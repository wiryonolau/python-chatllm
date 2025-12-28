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
    usage_percent: float = 0  # Changed from cpu_percent/usage_percent
    device_memory_mb: float = 0  # Changed from gpu_memory_mb
    confidence: float = 0
    is_erp: bool = False
    device_type: str = "cpu"  # Add device type

class PerformanceMonitor:
    def __init__(self, log_file: str = "performance_logs.jsonl", use_cuda: bool = True):
        self.log_file = log_file
        self.metrics_history: List[PerformanceMetrics] = []
        self.use_cuda = use_cuda
        self._initialize_device()
    
    def _initialize_device(self):
        """Initialize device monitoring"""
        self.has_gpu = False
        self.device_type = "cpu"
        
        if self.use_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    gpus = GPUtil.getGPUs()
                    self.has_gpu = len(gpus) > 0
                    self.device_type = "cuda"
                    print(f"✅ GPU monitoring enabled: {torch.cuda.get_device_name(0)}")
                else:
                    print("⚠️  CUDA requested but not available, using CPU")
            except:
                print("⚠️  Failed to initialize CUDA, using CPU")
        else:
            print("⚙️  CPU mode enforced")
    
    def start_request(self, query: str) -> dict:
        """Start timing a request"""
        return {
            'start_time': time.time(),
            'query': query,
            'process': psutil.Process(),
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
        
        # Get usage metrics based on device type
        usage_percent = 0
        device_memory_mb = 0
        
        if self.device_type == "cuda" and self.has_gpu:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    usage_percent = gpu.load * 100  # GPU utilization %
                    device_memory_mb = gpu.memoryUsed  # GPU VRAM used
            except:
                # Fallback to CPU metrics
                usage_percent = psutil.cpu_percent(interval=None)
                device_memory_mb = 0
        else:
            # CPU metrics
            usage_percent = psutil.cpu_percent(interval=None)
            device_memory_mb = 0
        
        # Calculate tokens per second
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
            usage_percent=usage_percent,
            device_memory_mb=device_memory_mb,
            confidence=confidence,
            is_erp=is_erp,
            device_type=self.device_type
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
            'device_type': self.device_type,
            'avg_processing_time': statistics.mean(processing_times) if processing_times else 0,
            'min_processing_time': min(processing_times) if processing_times else 0,
            'max_processing_time': max(processing_times) if processing_times else 0,
            'avg_tokens_per_second': statistics.mean(tokens_per_second) if tokens_per_second else 0,
            'erp_query_percentage': sum(1 for m in recent if m.is_erp) / len(recent) * 100 if recent else 0,
            'avg_confidence': statistics.mean([m.confidence for m in recent]) if recent else 0,
            'avg_memory_mb': statistics.mean([m.memory_usage_mb for m in recent]) if recent else 0,
            'avg_usage_percent': statistics.mean([m.usage_percent for m in recent]) if recent else 0,
            'avg_device_memory_mb': statistics.mean([m.device_memory_mb for m in recent]) if recent else 0,
        }
    
    def get_device_info(self) -> Dict:
        """Get current device information"""
        info = {
            'device_type': self.device_type,
            'has_gpu': self.has_gpu,
            'use_cuda': self.use_cuda,
        }
        
        if self.device_type == "cuda" and self.has_gpu:
            try:
                import torch
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    info.update({
                        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else gpu.name,
                        'gpu_memory_total_mb': gpu.memoryTotal,
                        'gpu_memory_free_mb': gpu.memoryFree,
                        'gpu_memory_used_mb': gpu.memoryUsed,
                        'gpu_temperature': gpu.temperature,
                    })
            except:
                pass
        else:
            info.update({
                'cpu_cores': psutil.cpu_count(),
                'cpu_freq': psutil.cpu_freq().current if psutil.cpu_freq() else None,
                'total_memory_mb': psutil.virtual_memory().total / 1024 / 1024,
            })
        
        return info