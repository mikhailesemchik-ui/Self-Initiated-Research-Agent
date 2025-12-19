"""Initialize the database schema."""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from research_agent.config import get_settings
from research_agent.database.connection import get_db
from research_agent.database.schema import SCHEMA_VERSION, get_init_schema_sql

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Initialize database with schema."""
    settings = get_settings()
    db = get_db()

    logger.info(f"Initializing database at {settings.database_path}")

    # Check if schema already exists
    current_version = db.get_schema_version()
    if current_version is not None:
        logger.warning(
            f"Database already initialized with schema version {current_version}"
        )
        response = input("Do you want to reinitialize? This will keep existing data (y/N): ")
        if response.lower() != "y":
            logger.info("Aborted")
            return

    # Initialize schema
    schema_sql = get_init_schema_sql()
    db.initialize_schema(schema_sql)

    # Set schema version
    db.set_schema_version(SCHEMA_VERSION)

    logger.info(f"Database initialized successfully with schema version {SCHEMA_VERSION}")
    logger.info(f"Database location: {settings.database_path}")


if __name__ == "__main__":
    main()
