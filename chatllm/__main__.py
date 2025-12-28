#!/usr/bin/env python3
"""
Entry point for: python -m chatllm
"""

import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description="ERP Chat LLM")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    parser.add_argument("--cuda", action="store_true", help="Use cuda if available")
    
    args = parser.parse_args()
    
    from chatllm.web_ui import run_app
    run_app(host=args.host, port=args.port, debug=args.debug, use_cuda=args.cuda)

if __name__ == "__main__":
    main()