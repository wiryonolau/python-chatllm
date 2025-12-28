### Windows
```ps1
virtualenv.exe .env
./.env/Scripts/Activate.ps1
```

Install dependency
```ps1
./deps.ps1
python download_models.py
```

Enable torch cuda
```
pip install --upgrade 
--force-reinstall  torch --index-url https://download.pytorch.org/whl/cu121
```