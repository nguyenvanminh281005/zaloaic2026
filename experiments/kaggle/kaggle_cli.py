"""Load the ignored project token without putting it in process arguments."""
import os
from pathlib import Path

token_file = Path(__file__).resolve().parents[2] / '.kaggle' / 'access_token'
if token_file.is_file():
    os.environ['KAGGLE_API_TOKEN'] = token_file.read_text(encoding='utf-8').strip()
from kaggle.cli import main

main()
