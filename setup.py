"""
Setup and initialization scripts for the RAG system
"""
import os
import sys
from pathlib import Path
import subprocess
import logging

def setup_environment():
    """Setup the Python environment and install dependencies"""
    print("Setting up RAG system environment...")
    
    # Create necessary directories
    directories = [
        "data/pdfs",
        "data/metadata", 
        "data/chroma_db",
        "data/logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Install dependencies
    print("Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        return False
    
    return True

def create_env_file():
    """Create .env file from template"""
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if env_file.exists():
        print(".env file already exists")
        return True
    
    if not env_example.exists():
        print("Error: .env.example file not found")
        return False
    
    # Copy example to .env
    with open(env_example, 'r') as src, open(env_file, 'w') as dst:
        dst.write(src.read())
    
    print("Created .env file from template")
    print("Please edit .env file with your actual configuration values")
    return True

def verify_configuration():
    """Verify that configuration is properly set"""
    from dotenv import load_dotenv
    load_dotenv()
    
    required_vars = ['USERNAME', 'PASSWORD', 'TENANT', 'SERVER']
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var) or os.getenv(var) == f'your_{var.lower()}':
            missing_vars.append(var)
    
    if missing_vars:
        print(f"Warning: The following environment variables need to be configured: {', '.join(missing_vars)}")
        print("Please edit the .env file with your actual Preservica credentials")
        return False
    
    print("Configuration verified successfully")
    return True

def main():
    """Main setup function"""
    print("Digital Archive RAG System Setup")
    print("=" * 40)
    
    # Setup environment
    if not setup_environment():
        print("Setup failed during environment setup")
        return 1
    
    # Create .env file
    if not create_env_file():
        print("Setup failed during .env file creation")
        return 1
    
    # Verify configuration
    verify_configuration()
    
    print("\nSetup complete!")
    print("\nNext steps:")
    print("1. Edit .env file with your Preservica credentials")
    print("2. Add your OpenAI API key to .env file (optional, for LLM features)")
    print("3. Download assets using: python src/enhanced_preservica_downloader.py --asset <asset_id> ./data/pdfs")
    print("4. Start the web interface: python src/api/web_interface.py")
    print("5. Or use the CLI: python src/cli.py interactive")
    
    return 0

if __name__ == "__main__":
    exit(main())

