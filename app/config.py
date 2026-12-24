import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENTS = {
    "governance": "00_Master_HR_Policy_Index_and_Governance_Guide.pdf",
    "conduct": "01_Code_of_Business_Conduct_and_Ethics_Policy.pdf",
    "eeo": "02_Equal_Employment_Opportunity_Anti_Harassment_Policy.pdf",
    "leave": "03_Global_Leave_Attendance_and_Flexible_Work_Policy.pdf",
    "travel": "04_Travel_and_Business_Expense_Reimbursement_Policy.pdf",
    "compensation": "07_Compensation_Benefits_and_Payroll_Governance_Policy.pdf",
}


@dataclass(frozen=True)
class Settings:
    policy_dir: Path
    data_dir: Path
    log_dir: Path
    embed_model: str
    chunk_delimiter: str
    chunk_size: int
    chunk_overlap: int
    secrets_file: Path = Path.home() / ".secrets" / "hr-agent.env"
    groq_model: str = "openai/gpt-oss-120b"
    groq_router_model: str = "openai/gpt-oss-120b"
    groq_fallback_models: tuple[str, ...] = ("qwen/qwen3.8-27b", "openai/gpt-oss-20b")
    force_ipv4: bool = True
    cache_hours: float = 24

    def __post_init__(self):
        if not self.chunk_delimiter:
            raise ValueError("CHUNK_DELIMITER must not be empty")
        if not 0 <= self.chunk_overlap < self.chunk_size <= 510:
            raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE <= 510")


def load_settings() -> Settings:
    env = os.environ.get
    chunk_size = int(env("CHUNK_SIZE", "400"))
    return Settings(
        policy_dir=Path(env("POLICY_DIR", str(PROJECT_ROOT / "policies"))),
        data_dir=Path(env("DATA_DIR", str(PROJECT_ROOT / "data"))),
        log_dir=Path(env("LOG_DIR", str(PROJECT_ROOT / "logs"))),
        embed_model=env("EMBED_MODEL", "BAAI/bge-large-en-v1.5"),
        # Allows "\n\n" to be typed literally in a shell variable.
        chunk_delimiter=env("CHUNK_DELIMITER", "\n\n").replace("\\n", "\n"),
        chunk_size=chunk_size,
        chunk_overlap=int(env("CHUNK_OVERLAP", str(chunk_size // 5))),
        secrets_file=Path(env("SECRETS_FILE", str(Path.home() / ".secrets" / "hr-agent.env"))),
        groq_model=env("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_router_model=env("GROQ_ROUTER_MODEL", "openai/gpt-oss-120b"),
        groq_fallback_models=tuple(
            name.strip()
            for name in env("GROQ_FALLBACK_MODELS", "qwen/qwen3.8-27b,openai/gpt-oss-20b").split(",")
            if name.strip()
        ),
        force_ipv4=env("FORCE_IPV4", "true").lower() in ("1", "true", "yes"),
        cache_hours=float(env("CACHE_HOURS", "24")),
    )
