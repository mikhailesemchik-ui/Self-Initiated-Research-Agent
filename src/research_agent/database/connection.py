"""SQLite connection manager with context management."""

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from ..config import get_settings

logger = logging.getLogger(__name__)


class DatabaseConnection:
    """
    SQLite database connection manager.

    Provides context managers for database operations with proper
    transaction handling and connection cleanup.
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize database connection manager.

        Args:
            db_path: Path to SQLite database file. If None, uses config setting.
        """
        self.db_path = db_path or get_settings().database_path
        self._ensure_database_directory()

    def _ensure_database_directory(self) -> None:
        """Create database directory if it doesn't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        """
        Get a new SQLite connection.

        Returns:
            sqlite3.Connection: Database connection with row factory set

        Example:
            >>> db = DatabaseConnection()
            >>> conn = db.get_connection()
            >>> cursor = conn.cursor()
            >>> cursor.execute("SELECT * FROM papers")
        """
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row  # Return rows as dict-like objects
        return conn

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager for database connections.

        Automatically commits on success and rolls back on errors.
        Always closes the connection when done.

        Yields:
            sqlite3.Connection: Database connection

        Example:
            >>> db = DatabaseConnection()
            >>> with db.connection() as conn:
            ...     cursor = conn.cursor()
            ...     cursor.execute("INSERT INTO papers (...) VALUES (...)")
        """
        conn = self.get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error, rolling back: {e}")
            raise
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager for explicit transactions.

        Similar to connection() but emphasizes transactional behavior.

        Yields:
            sqlite3.Connection: Database connection

        Example:
            >>> db = DatabaseConnection()
            >>> with db.transaction() as conn:
            ...     cursor = conn.cursor()
            ...     cursor.execute("INSERT INTO papers (...) VALUES (...)")
            ...     cursor.execute("INSERT INTO scored_papers (...) VALUES (...)")
        """
        with self.connection() as conn:
            yield conn

    def execute_script(self, script: str) -> None:
        """
        Execute a SQL script (multiple statements).

        Args:
            script: SQL script containing multiple statements

        Raises:
            sqlite3.Error: If script execution fails

        Example:
            >>> db = DatabaseConnection()
            >>> db.execute_script(\"\"\"
            ...     CREATE TABLE test (id INTEGER PRIMARY KEY);
            ...     INSERT INTO test (id) VALUES (1);
            ... \"\"\")
        """
        with self.connection() as conn:
            conn.executescript(script)
            logger.info("Successfully executed SQL script")

    def initialize_schema(self, schema_sql: str) -> None:
        """
        Initialize database schema.

        Args:
            schema_sql: Complete SQL for schema initialization

        Example:
            >>> from .schema import get_init_schema_sql
            >>> db = DatabaseConnection()
            >>> db.initialize_schema(get_init_schema_sql())
        """
        logger.info(f"Initializing database schema at {self.db_path}")
        self.execute_script(schema_sql)
        logger.info("Database schema initialized successfully")

    def get_schema_version(self) -> Optional[int]:
        """
        Get current schema version from database.

        Returns:
            Optional[int]: Schema version number, or None if not set

        Example:
            >>> db = DatabaseConnection()
            >>> version = db.get_schema_version()
            >>> print(f"Schema version: {version}")
        """
        with self.connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
                )
                row = cursor.fetchone()
                return row["version"] if row else None
            except sqlite3.OperationalError:
                # Table doesn't exist yet
                return None

    def set_schema_version(self, version: int) -> None:
        """
        Set schema version in database.

        Args:
            version: Schema version number to set

        Example:
            >>> db = DatabaseConnection()
            >>> db.set_schema_version(1)
        """
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO schema_version (version) VALUES (?)",
                (version,),
            )
            logger.info(f"Set schema version to {version}")


def get_db() -> DatabaseConnection:
    """
    Get database connection instance.

    Returns:
        DatabaseConnection: Database connection manager

    Example:
        >>> db = get_db()
        >>> with db.connection() as conn:
        ...     cursor = conn.cursor()
        ...     cursor.execute("SELECT COUNT(*) FROM papers")
    """
    return DatabaseConnection()
