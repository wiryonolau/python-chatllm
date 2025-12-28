### Windows
Install cuda >12 ok
Torch Cuda 121 currently only works with python 3.11 

Install python3.11 globally in ProgramFiles is preferable and enable env PATH

Use virtual environment
```ps1
pip install virtualenv
virtualenv.exe -v python3.11 .env

Always run this before running all command bellow
```
./.env/Scripts/Activate.ps1
```

Install dependency
```ps1
./deps.ps1
# This is about >10GB download
python download_models.py
```

If you have Cuda but torch doesnt detect try reinstall torch with cuda121
```
pip install --upgrade 
--force-reinstall  torch --index-url https://download.pytorch.org/whl/cu121
```

Run minimal chat
```
python -m chatllm
```

Run benchmark after chat started
```
python benchmark.py
```

