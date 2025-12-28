import asyncio
import aiohttp
import time
import statistics
from typing import List, Dict
import json

class LLMBenchmark:
    def __init__(self, base_url: str = "http://localhost:8080"):
        self.base_url = base_url
    
    async def test_connection(self):
        """Test if server is reachable"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/health", timeout=5) as response:
                    if response.status == 200:
                        data = await response.json()
                        print(f"✅ Server is running: {data}")
                        return True
        except Exception as e:
            print(f"❌ Cannot connect to server: {e}")
            print(f"   Make sure server is running at {self.base_url}")
            return False
        return False
    
    async def run_single_test(self, query: str) -> Dict:
        """Test a single query"""
        start_time = time.time()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/chat",
                    json={"message": query},
                    timeout=30  # 30 second timeout
                ) as response:
                    data = await response.json()
                    end_time = time.time()
                    
                    return {
                        'success': True,
                        'time': end_time - start_time,
                        'response': data.get('response', '')[:50],
                        'tokens_per_second': data.get('tokens_per_second', 0),
                        'processing_time_ms': data.get('processing_time_ms', 0)
                    }
        except asyncio.TimeoutError:
            return {'success': False, 'error': 'Timeout after 30s'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    async def run_basic_benchmark(self, num_queries: int = 10, concurrent: int = 1):
        """Run basic benchmark with proper error handling"""
        print(f"\n📊 Testing {num_queries} queries with {concurrent} concurrent...")
        
        queries = ["What is inventory management?"] * num_queries
        
        results = []
        start_time = time.time()
        
        async def send_query(session, query):
            query_start = time.time()
            try:
                async with session.post(
                    f"{self.base_url}/chat",
                    json={"message": query},
                    timeout=30
                ) as response:
                    data = await response.json()
                    return {
                        'success': True,
                        'time': time.time() - query_start,
                        'processing_time': data.get('processing_time_ms', 0) / 1000
                    }
            except Exception as e:
                return {
                    'success': False,
                    'time': time.time() - query_start,
                    'error': str(e)
                }
        
        async with aiohttp.ClientSession() as session:
            # Send in batches
            for i in range(0, len(queries), concurrent):
                batch = queries[i:i+concurrent]
                tasks = [send_query(session, q) for q in batch]
                batch_results = await asyncio.gather(*tasks)
                results.extend(batch_results)
                
                # Small delay between batches
                await asyncio.sleep(0.1)
        
        total_time = time.time() - start_time
        
        # Analyze results
        successful = [r for r in results if r['success']]
        times = [r['time'] for r in successful]
        
        if not successful:
            print("   ❌ All requests failed!")
            return {
                'qps': 0,
                'success_rate': 0,
                'avg_time': 0,
                'total_time': total_time
            }
        
        qps = len(successful) / total_time
        success_rate = len(successful) / len(results) * 100
        
        print(f"   ✅ Success: {len(successful)}/{len(results)} ({success_rate:.1f}%)")
        print(f"   ⏱️  QPS: {qps:.2f}")
        print(f"   🕒 Avg time: {statistics.mean(times) if times else 0:.2f}s")
        
        return {
            'qps': qps,
            'success_rate': success_rate,
            'avg_time': statistics.mean(times) if times else 0,
            'total_time': total_time,
            'sample_times': times[:5]  # First 5 times
        }
    
    async def diagnose_performance(self):
        """Diagnose performance issues"""
        print("\n🔍 Performance Diagnosis")
        print("=" * 40)
        
        # Test 1: Simple health check
        print("1. Health check...")
        if not await self.test_connection():
            return
        
        # Test 2: Single query
        print("2. Single query test...")
        single_result = await self.run_single_test("Hello")
        if single_result['success']:
            print(f"   ✅ Response: {single_result['response']}")
            print(f"   ⏱️  Time: {single_result['time']:.2f}s")
            print(f"   🚀 Tokens/sec: {single_result['tokens_per_second']:.1f}")
        else:
            print(f"   ❌ Failed: {single_result.get('error')}")
        
        # Test 3: Small batch
        print("3. Small batch test (3 queries, sequential)...")
        batch_result = await self.run_basic_benchmark(num_queries=3, concurrent=1)
        
        # Test 4: Concurrent test
        if batch_result['success_rate'] > 0:
            print("4. Concurrent test (5 queries, 2 concurrent)...")
            await self.run_basic_benchmark(num_queries=5, concurrent=2)
        
        # Recommendations
        print("\n💡 Recommendations:")
        
        if batch_result['qps'] < 0.1:
            print("   • Server is VERY slow (>10s per query)")
            print("   • Check GPU/CPU usage")
            print("   • Reduce model size or use quantization")
        
        if batch_result['success_rate'] < 50:
            print("   • Many requests failing")
            print("   • Check server logs for errors")
            print("   • Increase timeout in config")
        
        if single_result.get('tokens_per_second', 0) < 1:
            print("   • Token generation is very slow")
            print("   • Model might be too large for hardware")

async def main():
    benchmark = LLMBenchmark()
    
    print("=" * 60)
    print("🔧 ERP Chat LLM Performance Diagnostics")
    print("=" * 60)
    
    await benchmark.diagnose_performance()
    
    print("\n" + "=" * 60)
    print("📊 Running Full Benchmark...")
    print("=" * 60)
    
    # Only run full benchmark if basic tests pass
    try:
        # Test connection first
        if not await benchmark.test_connection():
            return
        
        # Run progressive tests
        results = {}
        
        # Single request baseline
        print("\n1️⃣  Baseline (1 query)...")
        single_query = ["What's inventory?"]
        async with aiohttp.ClientSession() as session:
            start = time.time()
            async with session.post(
                f"{benchmark.base_url}/chat",
                json={"message": single_query[0]},
                timeout=60
            ) as response:
                data = await response.json()
                elapsed = time.time() - start
        
        print(f"   Time: {elapsed:.2f}s")
        print(f"   Server processing: {data.get('processing_time_ms', 0)/1000:.2f}s")
        print(f"   Tokens/sec: {data.get('tokens_per_second', 0):.1f}")
        
        # Small concurrent test if baseline works
        if elapsed < 30:  # If baseline is reasonable
            print("\n2️⃣  Concurrent test (4 queries, 2 concurrent)...")
            test_result = await benchmark.run_basic_benchmark(num_queries=4, concurrent=2)
            results['concurrent_2'] = test_result
            
            if test_result['qps'] > 0.1:  # If concurrent works
                print("\n3️⃣  Load test (10 queries, 3 concurrent)...")
                load_result = await benchmark.run_basic_benchmark(num_queries=10, concurrent=3)
                results['load_test'] = load_result
        
        # Save results
        with open('benchmark_diagnosis.json', 'w') as f:
            json.dump({
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'results': results,
                'single_query': {
                    'time': elapsed,
                    'tokens_per_second': data.get('tokens_per_second', 0)
                }
            }, f, indent=2)
        
        print(f"\n✅ Diagnosis complete! Results saved to benchmark_diagnosis.json")
        
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(main())