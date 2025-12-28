import asyncio
import aiohttp
import time
import statistics
from typing import List, Dict, Tuple, Optional, Any
import json
import numpy as np

class LLMBenchmark:
    def __init__(self, base_url: str = "http://localhost:8080"):
        self.base_url = base_url
    
    async def run_benchmark(self, queries: List[str], concurrent_requests: int = 1):
        """Run benchmark with multiple queries and measure throughput"""
        results = []
        start_time = time.time()
        
        async def send_query(session, query):
            query_start = time.time()
            try:
                async with session.post(f"{self.base_url}/chat", 
                                       json={"message": query},
                                       timeout=aiohttp.ClientTimeout(total=60)) as response:
                    
                    # Get the response data
                    response_data = await response.json()
                    
                    # Calculate client-side processing time
                    client_processing_time = time.time() - query_start
                    
                    # Extract data from QueryResult structure with safe access
                    return {
                        'query': query,
                        'success': True,
                        'client_processing_time': client_processing_time,
                        'server_processing_time': response_data.get('processing_time', 0) or 0,
                        'confidence': float(response_data.get('confidence', 0) or 0),
                        'is_erp': bool(response_data.get('is_erp', False)),
                        'reason': str(response_data.get('reason', '')),
                        'tokens_used': int(response_data.get('tokens_used', 0) or 0),
                        'tokens_per_second': float(response_data.get('tokens_per_second', 0) or 0),
                        'memory_usage_mb': float(response_data.get('memory_usage_mb', 0) or 0),
                        'gpu_usage_percent': float(response_data.get('gpu_usage_percent', 0) or 0),
                        'response_text': str(response_data.get('response', ''))[:100]  # First 100 chars
                    }
            except asyncio.TimeoutError:
                return {
                    'query': query,
                    'success': False,
                    'error': 'Request timeout (60s)',
                    'client_processing_time': time.time() - query_start
                }
            except Exception as e:
                return {
                    'query': query,
                    'success': False,
                    'error': str(e)[:100],
                    'client_processing_time': time.time() - query_start
                }
        
        # Run concurrent requests
        async with aiohttp.ClientSession() as session:
            # Create all tasks at once for proper throughput measurement
            tasks = []
            for query in queries:
                tasks.append(send_query(session, query))
            
            # Execute all tasks concurrently
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions from gather
        valid_results = []
        for result in results:
            if isinstance(result, Exception):
                valid_results.append({
                    'query': 'unknown',
                    'success': False,
                    'error': str(result)[:100],
                    'client_processing_time': 0
                })
            else:
                valid_results.append(result)
        
        total_time = time.time() - start_time
        
        return self._analyze_results(valid_results, total_time, len(queries), concurrent_requests)
    
    def _safe_get(self, data: Dict, key: str, default: Any = None):
        """Safely get value from dictionary with nested key support"""
        try:
            value = data.get(key, default)
            if value is None:
                return default
            return value
        except (KeyError, AttributeError, TypeError):
            return default
    
    def _analyze_results(self, results: List[Dict], total_time: float, 
                        total_queries: int, concurrent_requests: int) -> Dict:
        """Analyze benchmark results with throughput calculation"""
        successful = [r for r in results if self._safe_get(r, 'success', False)]
        
        if not successful:
            return {
                'error': 'No successful requests', 
                'failed_results': results,
                'benchmark_config': {
                    'total_queries': total_queries,
                    'concurrent_requests': concurrent_requests,
                    'total_duration': total_time
                },
                'throughput': {
                    'queries_per_second': 0,
                    'successful_queries_per_second': 0,
                    'total_queries': len(results),
                    'successful_queries': 0,
                    'failed_queries': len(results),
                    'success_rate': 0
                }
            }
        
        # Client-side processing times (includes network latency)
        client_times = [self._safe_get(r, 'client_processing_time', 0) for r in successful]
        
        # Server-side processing times (from PerformanceMonitor)
        server_times = []
        network_latencies = []
        
        for r in successful:
            server_time = self._safe_get(r, 'server_processing_time', 0)
            if server_time and server_time > 0:
                server_times.append(server_time)
                client_time = self._safe_get(r, 'client_processing_time', 0)
                if client_time and client_time > server_time:
                    network_latencies.append(client_time - server_time)
        
        # Performance metrics with safe access
        tokens_per_second = []
        tokens_used_list = []
        memory_usage_list = []
        gpu_usage_list = []
        confidence_list = []
        
        for r in successful:
            tps = self._safe_get(r, 'tokens_per_second', 0)
            if tps and tps > 0:
                tokens_per_second.append(tps)
            
            tokens_used = self._safe_get(r, 'tokens_used', 0)
            if tokens_used:
                tokens_used_list.append(tokens_used)
            
            memory = self._safe_get(r, 'memory_usage_mb', 0)
            if memory:
                memory_usage_list.append(memory)
            
            gpu = self._safe_get(r, 'gpu_usage_percent', 0)
            if gpu:
                gpu_usage_list.append(gpu)
            
            conf = self._safe_get(r, 'confidence', 0)
            if conf:
                confidence_list.append(conf)
        
        # Calculate throughput
        queries_per_second = len(successful) / total_time if total_time > 0 else 0
        
        # Calculate percentiles for client times
        sorted_client = sorted(client_times)
        p50_client = sorted_client[int(len(sorted_client) * 0.50)] if sorted_client else 0
        p90_client = sorted_client[int(len(sorted_client) * 0.90)] if sorted_client else 0
        p95_client = sorted_client[int(len(sorted_client) * 0.95)] if sorted_client else 0
        p99_client = sorted_client[int(len(sorted_client) * 0.99)] if sorted_client else 0
        
        # Count ERP queries
        erp_count = sum(1 for r in successful if self._safe_get(r, 'is_erp', False))
        
        result_dict = {
            # Benchmark configuration
            'benchmark_config': {
                'total_queries': total_queries,
                'concurrent_requests': concurrent_requests,
                'total_duration': total_time
            },
            
            # Throughput metrics
            'throughput': {
                'queries_per_second': queries_per_second,
                'successful_queries_per_second': len(successful) / total_time if total_time > 0 else 0,
                'total_queries': len(results),
                'successful_queries': len(successful),
                'failed_queries': len(results) - len(successful),
                'success_rate': (len(successful) / len(results)) * 100 if results else 0
            },
            
            # Latency metrics (client-side = total time user waits)
            'latency_client': {
                'avg_total_time': statistics.mean(client_times) if client_times else 0,
                'min_total_time': min(client_times) if client_times else 0,
                'max_total_time': max(client_times) if client_times else 0,
                'p50_total_time': p50_client,
                'p90_total_time': p90_client,
                'p95_total_time': p95_client,
                'p99_total_time': p99_client
            },
            
            # Server performance metrics (from PerformanceMonitor)
            'latency_server': {
                'avg_processing_time': statistics.mean(server_times) if server_times else 0,
                'min_processing_time': min(server_times) if server_times else 0,
                'max_processing_time': max(server_times) if server_times else 0,
                'sample_size': len(server_times)
            },
            
            # Network metrics
            'network': {
                'avg_network_latency': statistics.mean(network_latencies) if network_latencies else 0,
                'min_network_latency': min(network_latencies) if network_latencies else 0,
                'max_network_latency': max(network_latencies) if network_latencies else 0,
                'sample_size': len(network_latencies)
            },
            
            # Performance metrics from QueryResult
            'performance': {
                'avg_tokens_per_second': statistics.mean(tokens_per_second) if tokens_per_second else 0,
                'max_tokens_per_second': max(tokens_per_second) if tokens_per_second else 0,
                'avg_tokens_used': statistics.mean(tokens_used_list) if tokens_used_list else 0,
                'avg_memory_usage_mb': statistics.mean(memory_usage_list) if memory_usage_list else 0,
                'avg_gpu_usage_percent': statistics.mean(gpu_usage_list) if gpu_usage_list else 0,
                'sample_sizes': {
                    'tokens_per_second': len(tokens_per_second),
                    'tokens_used': len(tokens_used_list),
                    'memory_usage': len(memory_usage_list),
                    'gpu_usage': len(gpu_usage_list)
                }
            },
            
            # Business metrics
            'business': {
                'erp_query_rate': (erp_count / len(successful) * 100) if successful else 0,
                'avg_confidence': statistics.mean(confidence_list) if confidence_list else 0,
                'reasons_distribution': self._count_reasons(successful)
            },
            
            # Error analysis (if any)
            'errors': {
                'error_count': len([r for r in results if not self._safe_get(r, 'success', False)]),
                'error_types': self._count_error_types([r for r in results if not self._safe_get(r, 'success', False)])
            }
        }
        
        return result_dict
    
    def _count_reasons(self, successful_requests: List[Dict]) -> Dict:
        """Count distribution of reason codes"""
        reasons = {}
        for r in successful_requests:
            reason = self._safe_get(r, 'reason', 'unknown')
            reasons[reason] = reasons.get(reason, 0) + 1
        return reasons
    
    def _count_error_types(self, failed_requests: List[Dict]) -> Dict:
        """Count distribution of error types"""
        errors = {}
        for r in failed_requests:
            error = self._safe_get(r, 'error', 'unknown')
            errors[error] = errors.get(error, 0) + 1
        return errors

    async def run_throughput_test(self, duration_seconds: int = 30, 
                                 concurrent_requests: int = 10,
                                 warmup_seconds: int = 5):
        """Run sustained throughput test for specified duration"""
        print(f"\n🚀 Starting throughput test: {duration_seconds}s with {concurrent_requests} concurrent requests")
        
        # Generate queries
        queries = self.generate_test_queries(concurrent_requests * 20)
        all_results = []
        
        # Worker function with better error handling
        async def worker(session, worker_id, stop_event, results_queue):
            """Worker that continuously sends requests"""
            query_index = worker_id
            
            while not stop_event.is_set():
                query = queries[query_index % len(queries)]
                query_start = time.time()
                
                try:
                    async with session.post(f"{self.base_url}/chat", 
                                           json={"message": query},
                                           timeout=aiohttp.ClientTimeout(total=30)) as response:
                        
                        response_data = await response.json()
                        processing_time = time.time() - query_start
                        
                        result = {
                            'worker_id': worker_id,
                            'query': query,
                            'success': True,
                            'timestamp': time.time(),
                            'client_processing_time': processing_time,
                            'server_processing_time': self._safe_get(response_data, 'processing_time', 0),
                            'tokens_per_second': self._safe_get(response_data, 'tokens_per_second', 0),
                            'is_erp': self._safe_get(response_data, 'is_erp', False)
                        }
                        
                        await results_queue.put(result)
                        
                except Exception as e:
                    error_result = {
                        'worker_id': worker_id,
                        'query': query,
                        'success': False,
                        'timestamp': time.time(),
                        'client_processing_time': time.time() - query_start,
                        'error': str(e)[:100]
                    }
                    await results_queue.put(error_result)
                
                query_index += concurrent_requests
                
                # Small delay to avoid overwhelming
                await asyncio.sleep(0.01)
            
            return True
        
        # Collector function
        async def collector(stop_event, results_queue, collected_results):
            """Collect results from queue"""
            while not stop_event.is_set() or not results_queue.empty():
                try:
                    result = await asyncio.wait_for(results_queue.get(), timeout=0.1)
                    collected_results.append(result)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    print(f"Collector error: {e}")
        
        # Run throughput test
        start_time = time.time()
        stop_event = asyncio.Event()
        results_queue = asyncio.Queue()
        collected_results = []
        
        try:
            async with aiohttp.ClientSession() as session:
                # Create workers
                workers = []
                for i in range(concurrent_requests):
                    workers.append(asyncio.create_task(worker(session, i, stop_event, results_queue)))
                
                # Start collector
                collector_task = asyncio.create_task(collector(stop_event, results_queue, collected_results))
                
                # Warm-up period
                print(f"   Warming up for {warmup_seconds} seconds...")
                await asyncio.sleep(warmup_seconds)
                
                # Clear warm-up results
                collected_results.clear()
                
                # Main test duration
                print(f"   Running main test for {duration_seconds} seconds...")
                main_start = time.time()
                
                # Schedule stop
                async def stop_after_delay():
                    await asyncio.sleep(duration_seconds)
                    stop_event.set()
                
                stop_task = asyncio.create_task(stop_after_delay())
                
                # Wait for stop signal
                await stop_task
                
                # Cancel workers
                for worker_task in workers:
                    worker_task.cancel()
                
                # Wait for workers to complete
                try:
                    await asyncio.gather(*workers, return_exceptions=True)
                except:
                    pass
                
                # Let collector finish
                await asyncio.sleep(1)
                collector_task.cancel()
                
                try:
                    await collector_task
                except asyncio.CancelledError:
                    pass
                
        except Exception as e:
            print(f"Throughput test error: {e}")
            stop_event.set()
        
        total_time = time.time() - start_time
        
        # Filter results to main test period only
        main_test_results = []
        for result in collected_results:
            timestamp = self._safe_get(result, 'timestamp', 0)
            if timestamp >= main_start:
                main_test_results.append(result)
        
        main_test_time = time.time() - main_start if main_test_results else 0
        
        # Analyze throughput
        throughput_analysis = self._analyze_throughput_over_time(main_test_results, main_test_time)
        
        # Get detailed results
        detailed_results = self._analyze_results(main_test_results, main_test_time, 
                                                len(main_test_results), concurrent_requests)
        
        return {
            'throughput_test': {
                'duration_seconds': duration_seconds,
                'warmup_seconds': warmup_seconds,
                'concurrent_requests': concurrent_requests,
                'total_queries_sent': len(main_test_results),
                'actual_test_duration': main_test_time,
                'total_duration': total_time
            },
            'throughput_analysis': throughput_analysis,
            'detailed_results': detailed_results
        }
    
    def _analyze_throughput_over_time(self, results: List[Dict], total_duration: float):
        """Analyze how throughput changes over time"""
        if not results or total_duration <= 0:
            return {
                'throughput_over_time': [],
                'stability': {
                    'avg_throughput': 0,
                    'std_dev_throughput': 0,
                    'min_throughput': 0,
                    'max_throughput': 0,
                    'throughput_variation': 0
                }
            }
        
        try:
            # Sort by timestamp
            sorted_results = sorted(results, key=lambda x: self._safe_get(x, 'timestamp', 0))
            start_time = sorted_results[0]['timestamp'] if sorted_results else 0
            
            # Calculate throughput in 5-second windows
            window_seconds = 5
            throughput_windows = []
            
            for window_start in np.arange(0, total_duration, window_seconds):
                window_end = window_start + window_seconds
                window_queries = []
                
                for r in sorted_results:
                    timestamp = self._safe_get(r, 'timestamp', 0)
                    if window_start <= (timestamp - start_time) < window_end:
                        window_queries.append(r)
                
                successful_in_window = [r for r in window_queries if self._safe_get(r, 'success', False)]
                failed_in_window = [r for r in window_queries if not self._safe_get(r, 'success', False)]
                
                throughput_windows.append({
                    'time_window': f"{window_start:.1f}-{window_end:.1f}s",
                    'queries_in_window': len(window_queries),
                    'queries_per_second': len(window_queries) / window_seconds if window_seconds > 0 else 0,
                    'successful_per_second': len(successful_in_window) / window_seconds if window_seconds > 0 else 0,
                    'success_rate': (len(successful_in_window) / len(window_queries) * 100) if window_queries else 0,
                    'failed_queries': len(failed_in_window),
                    'avg_latency': statistics.mean([self._safe_get(r, 'client_processing_time', 0) for r in successful_in_window]) if successful_in_window else 0
                })
            
            # Calculate stability metrics
            throughputs = [w['queries_per_second'] for w in throughput_windows if w['queries_per_second'] > 0]
            
            if throughputs:
                avg_throughput = statistics.mean(throughputs)
                if len(throughputs) > 1:
                    std_dev = statistics.stdev(throughputs)
                else:
                    std_dev = 0
                
                stability = {
                    'avg_throughput': avg_throughput,
                    'std_dev_throughput': std_dev,
                    'min_throughput': min(throughputs),
                    'max_throughput': max(throughputs),
                    'throughput_variation': (std_dev / avg_throughput * 100) if avg_throughput > 0 else 0
                }
            else:
                stability = {
                    'avg_throughput': 0,
                    'std_dev_throughput': 0,
                    'min_throughput': 0,
                    'max_throughput': 0,
                    'throughput_variation': 0
                }
            
            return {
                'throughput_over_time': throughput_windows[:10],  # First 10 windows only
                'stability': stability
            }
            
        except Exception as e:
            print(f"Error in throughput analysis: {e}")
            return {
                'throughput_over_time': [],
                'stability': {
                    'avg_throughput': 0,
                    'std_dev_throughput': 0,
                    'min_throughput': 0,
                    'max_throughput': 0,
                    'throughput_variation': 0
                }
            }

    def generate_test_queries(self, num_queries: int = 50) -> List[str]:
        """Generate test queries for benchmarking"""
        erp_queries = [
            "What's our current inventory level for product X?",
            "Show me sales orders from last month",
            "Who are our top 5 customers by revenue?",
            "What purchase orders are pending?",
            "Generate a financial report for Q1",
            "List employees in the sales department",
            "What's our total revenue this year?",
            "Check stock for all products below reorder level",
            "Show supplier performance report",
            "What are our outstanding invoices?"
        ]
        
        non_erp_queries = [
            "Tell me a joke",
            "What's the weather like?",
            "Who won the world cup?",
            "Explain quantum physics",
            "What's the capital of France?",
            "How to cook pasta?",
            "Tell me about history",
            "What are some good books to read?",
            "How does a car engine work?",
            "What's the meaning of life?"
        ]
        
        # Mix ERP and non-ERP queries
        import random
        queries = []
        for i in range(num_queries):
            if random.random() > 0.3:  # 70% ERP queries
                queries.append(random.choice(erp_queries))
            else:
                queries.append(random.choice(non_erp_queries))
        
        return queries

async def main():
    benchmark = LLMBenchmark()
    
    print("=" * 60)
    print("🚀 ERP Chat LLM Performance Benchmark")
    print("=" * 60)
    
    try:
        # Test 1: Basic concurrency tests
        print("\n📊 Running basic concurrency tests...")
        queries = benchmark.generate_test_queries(60)
        
        print("\n1. Testing with 1 concurrent request (20 queries)...")
        result1 = await benchmark.run_benchmark(queries[:20], concurrent_requests=1)
        
        print("\n2. Testing with 5 concurrent requests (20 queries)...")
        result2 = await benchmark.run_benchmark(queries[20:40], concurrent_requests=5)
        
        print("\n3. Testing with 10 concurrent requests (20 queries)...")
        result3 = await benchmark.run_benchmark(queries[40:60], concurrent_requests=10)
        
        # Test 2: Throughput stress test (optional)
        print("\n" + "=" * 60)
        print("💥 Running throughput stress test...")
        print("=" * 60)
        
        throughput_result = await benchmark.run_throughput_test(
            duration_seconds=15,  # Shorter test for debugging
            concurrent_requests=3,  # Fewer concurrent for debugging
            warmup_seconds=3
        )
        
        # Save all results
        results = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'basic_tests': {
                'single_concurrent': result1,
                'five_concurrent': result2,
                'ten_concurrent': result3
            },
            'throughput_test': throughput_result
        }
        
        # Save to file
        with open('benchmark_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Print summary with safe access
        print("\n" + "=" * 60)
        print("📈 BENCHMARK SUMMARY")
        print("=" * 60)
        
        # Helper function for safe printing
        def safe_get(data, *keys, default="N/A"):
            """Safely get nested dictionary value"""
            try:
                for key in keys:
                    if isinstance(data, dict):
                        data = data.get(key, {})
                    else:
                        return default
                return data if data is not None and data != {} else default
            except:
                return default
        
        print(f"\n📊 Throughput (queries/second):")
        print(f"   • 1 concurrent: {safe_get(result1, 'throughput', 'queries_per_second', default=0):.2f} qps")
        print(f"   • 5 concurrent: {safe_get(result2, 'throughput', 'queries_per_second', default=0):.2f} qps")
        print(f"   • 10 concurrent: {safe_get(result3, 'throughput', 'queries_per_second', default=0):.2f} qps")
        
        # Throughput test results
        tp_details = safe_get(throughput_result, 'detailed_results', default={})
        print(f"\n💥 Sustained Throughput (15s test):")
        print(f"   • Average: {safe_get(tp_details, 'throughput', 'queries_per_second', default=0):.2f} qps")
        print(f"   • Success rate: {safe_get(tp_details, 'throughput', 'success_rate', default=0):.1f}%")
        print(f"   • Total queries: {safe_get(tp_details, 'throughput', 'total_queries', default=0)}")
        
        # Stability metrics
        stability = safe_get(throughput_result, 'throughput_analysis', 'stability', default={})
        print(f"\n📈 Throughput Stability:")
        print(f"   • Min: {safe_get(stability, 'min_throughput', default=0):.2f} qps")
        print(f"   • Max: {safe_get(stability, 'max_throughput', default=0):.2f} qps")
        print(f"   • Variation: {safe_get(stability, 'throughput_variation', default=0):.1f}%")
        
        print(f"\n⏱️  Client Latency (P95 - total wait time):")
        print(f"   • 1 concurrent: {safe_get(result1, 'latency_client', 'p95_total_time', default=0)*1000:.0f}ms")
        print(f"   • 5 concurrent: {safe_get(result2, 'latency_client', 'p95_total_time', default=0)*1000:.0f}ms")
        print(f"   • 10 concurrent: {safe_get(result3, 'latency_client', 'p95_total_time', default=0)*1000:.0f}ms")
        
        print(f"\n🖥️  Server Performance:")
        print(f"   • Avg server processing: {safe_get(result1, 'latency_server', 'avg_processing_time', default=0)*1000:.0f}ms")
        print(f"   • Avg tokens/sec: {safe_get(result1, 'performance', 'avg_tokens_per_second', default=0):.1f}")
        print(f"   • Avg GPU usage: {safe_get(result1, 'performance', 'avg_gpu_usage_percent', default=0):.1f}%")
        
        print(f"\n📊 Business Metrics:")
        print(f"   • ERP query rate: {safe_get(result1, 'business', 'erp_query_rate', default=0):.1f}%")
        print(f"   • Avg confidence: {safe_get(result1, 'business', 'avg_confidence', default=0):.2f}")
        
        print(f"\n✅ Benchmark complete! Results saved to benchmark_results.json")
        
    except Exception as e:
        print(f"\n❌ Benchmark failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(main())