# deps.ps1
<#
.SYNOPSIS
    Compile and install dependencies using uv and pip.
#>

param (
    [string]$Python = "python",           # Path to python executable
    [string]$CacheDir = "$PWD\.cache"    # Cache directory
)

function Remove-FileIfExists {
    param([string]$Path)
    if (Test-Path $Path) {
        Remove-Item $Path -Force
        Write-Host "Removed $Path"
    } else {
        Write-Host "$Path does not exist, skipping..."
    }
}

function Install-Uv {
    Write-Host "Installing/upgrading uv..."
    & $Python -m pip install --upgrade uv
    if ($LASTEXITCODE -ne 0) { throw "Failed to install uv" }
}

function Compile-Requirements {
    Write-Host "Compiling requirements.txt from setup.cfg..."
    & uv pip compile setup.cfg -o requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Failed to compile requirements" }
}

function Install-Requirements {
    Write-Host "Installing dependencies from requirements.txt..."
    & uv pip install --cache-dir $CacheDir -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Failed to install dependencies" }
}

# --- Main Script ---

# Step 1: Remove old requirements.txt
Remove-FileIfExists "requirements.txt"

# Step 2: Install/upgrade uv
Install-Uv

# Step 3: Compile requirements.txt
Compile-Requirements

# Step 4: Install dependencies
Install-Requirements

Write-Host "All dependencies installed successfully!"
