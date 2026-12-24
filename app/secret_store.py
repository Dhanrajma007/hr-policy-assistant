from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

KEY_NAME = "GROQ_API_KEY"


class SecretsError(Exception):
    pass


def load_groq_key(path: Path) -> SecretStr:
    """Read the key without touching os.environ; errors name the path, never the value."""
    if not path.is_file():
        raise SecretsError(f"Secrets file not found: {path}")
    value = (dotenv_values(path).get(KEY_NAME) or "").strip()
    if not value:
        raise SecretsError(f"{KEY_NAME} is missing or empty in {path}")
    return SecretStr(value)
