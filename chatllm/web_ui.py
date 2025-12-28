"""
aiohttp web interface with separate JS file
"""

from aiohttp import web
import aiohttp_jinja2
import jinja2
from pathlib import Path
import json

from .llm_service import get_llm_service
from .config import Config

def create_app(use_cuda=False):
    app = web.Application()
    
    # Create static directory for JS/CSS
    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(exist_ok=True)
    
    # Set up Jinja2 templates - use existing static directory
    templates_dir = static_dir  # Use the same static directory
    aiohttp_jinja2.setup(app, loader=jinja2.FileSystemLoader(str(templates_dir)))
    
    # Set up static files route
    app.router.add_static('/static/', path=str(static_dir), name='static')
    
    llm = get_llm_service(use_cuda=use_cuda)
    
    device_name = "CPU"
    if use_cuda:
        import torch
        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    @aiohttp_jinja2.template('index.html')  # index.html should be in static/
    async def home(request):
        # Hardware
    
        return {"device_name": device_name}
    
    async def chat(request):
        try:
            data = await request.json()
            message = data.get('message', '')
            
            if not message:
                return web.json_response({"error": "No message provided"}, status=400)
            
            result = llm.process_query(message)
            return web.json_response(result.to_dict())
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)
    
    async def health(request):
        return web.json_response({"status": "ok", "device_name": device_name})
    
    # Add routes
    app.router.add_get('/', home)
    app.router.add_post('/chat', chat)
    app.router.add_get('/health', health)
    
    return app

def run_app(host="127.0.0.1", port=8080, debug=False, use_cuda=False):
    """Run the aiohttp server - to be called from __main__.py"""
    import asyncio
    from aiohttp import web
    
    app = create_app(use_cuda=use_cuda)
    
    async def start_server():
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        
        print(f"🚀 Starting ERP Chat LLM on http://{host}:{port}")
        
        # Keep server running
        try:
            while True:
                await asyncio.sleep(3600)
        except KeyboardInterrupt:
            print("\n🛑 Shutting down server...")
        finally:
            await runner.cleanup()
    
    asyncio.run(start_server())