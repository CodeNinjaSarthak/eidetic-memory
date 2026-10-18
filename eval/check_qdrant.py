"""Quick Qdrant collection count check."""
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "backend" / "packages" / "config" / "src"))

from config.settings import Settings

load_dotenv(_repo_root / ".env.development")
settings = Settings()

if settings.qdrant_mode == "local":
    client = QdrantClient(path=settings.qdrant_local_path)
else:
    url = settings.qdrant_url or os.environ.get("QDRANT_URL", "")
    if url and not re.search(r":\d+$", url.split("://", 1)[-1]):
        url = f"{url}:6333"
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else os.environ.get("QDRANT_API_KEY")
    client = QdrantClient(url=url, api_key=api_key)

for col in client.get_collections().collections:
    info = client.get_collection(col.name)
    print(f"{col.name}: {info.points_count} points")
client.close()
