"""Database schema definitions for SQLite."""

# Schema version for migrations
SCHEMA_VERSION = 1

# SQL statements for creating tables
CREATE_PAPERS_TABLE = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    year INTEGER,
    url TEXT,
    citations INTEGER,
    source TEXT CHECK(source IN ('arxiv', 's2')) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_PAPERS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_papers_year ON papers(year);
CREATE INDEX IF NOT EXISTS idx_papers_source ON papers(source);
CREATE INDEX IF NOT EXISTS idx_papers_created_at ON papers(created_at);
"""

CREATE_SCORED_PAPERS_TABLE = """
CREATE TABLE IF NOT EXISTS scored_papers (
    scored_paper_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL,
    query TEXT NOT NULL,
    rel_score REAL NOT NULL,
    recency_score REAL NOT NULL,
    cite_score REAL NOT NULL,
    total_score REAL NOT NULL,
    weight_rel REAL NOT NULL,
    weight_recency REAL NOT NULL,
    weight_cite REAL NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
);
"""

CREATE_SCORED_PAPERS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_scored_papers_paper ON scored_papers(paper_id);
CREATE INDEX IF NOT EXISTS idx_scored_papers_query ON scored_papers(query);
CREATE INDEX IF NOT EXISTS idx_scored_papers_total_score ON scored_papers(total_score DESC);
"""

CREATE_CLUSTERS_TABLE = """
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    query TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_CLUSTERS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_clusters_query ON clusters(query);
"""

CREATE_CLUSTER_PAPERS_TABLE = """
CREATE TABLE IF NOT EXISTS cluster_papers (
    cluster_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    PRIMARY KEY (cluster_id, paper_id),
    FOREIGN KEY (cluster_id) REFERENCES clusters(cluster_id) ON DELETE CASCADE,
    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
);
"""

CREATE_REPORTS_TABLE = """
CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    synthesis_md TEXT NOT NULL,
    gaps_md TEXT NOT NULL,
    weight_rel REAL NOT NULL,
    weight_recency REAL NOT NULL,
    weight_cite REAL NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_REPORTS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_reports_query ON reports(query);
CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports(created_at DESC);
"""

CREATE_REPORT_PAPERS_TABLE = """
CREATE TABLE IF NOT EXISTS report_papers (
    report_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    rank_order INTEGER NOT NULL,
    PRIMARY KEY (report_id, paper_id),
    FOREIGN KEY (report_id) REFERENCES reports(report_id) ON DELETE CASCADE,
    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
);
"""

CREATE_REPORT_CLUSTERS_TABLE = """
CREATE TABLE IF NOT EXISTS report_clusters (
    report_id TEXT NOT NULL,
    cluster_id TEXT NOT NULL,
    PRIMARY KEY (report_id, cluster_id),
    FOREIGN KEY (report_id) REFERENCES reports(report_id) ON DELETE CASCADE,
    FOREIGN KEY (cluster_id) REFERENCES clusters(cluster_id) ON DELETE CASCADE
);
"""

CREATE_AGENT_SESSIONS_TABLE = """
CREATE TABLE IF NOT EXISTS agent_sessions (
    session_id TEXT PRIMARY KEY,
    original_query TEXT NOT NULL,
    current_query TEXT NOT NULL,
    iteration INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_CLARIFYING_QUESTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS clarifying_questions (
    question_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES agent_sessions(session_id) ON DELETE CASCADE
);
"""

CREATE_CLARIFYING_QUESTIONS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_questions_session ON clarifying_questions(session_id);
"""

CREATE_SCHEMA_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

# All table creation statements in order
ALL_TABLES = [
    CREATE_PAPERS_TABLE,
    CREATE_PAPERS_INDEXES,
    CREATE_SCORED_PAPERS_TABLE,
    CREATE_SCORED_PAPERS_INDEXES,
    CREATE_CLUSTERS_TABLE,
    CREATE_CLUSTERS_INDEXES,
    CREATE_CLUSTER_PAPERS_TABLE,
    CREATE_REPORTS_TABLE,
    CREATE_REPORTS_INDEXES,
    CREATE_REPORT_PAPERS_TABLE,
    CREATE_REPORT_CLUSTERS_TABLE,
    CREATE_AGENT_SESSIONS_TABLE,
    CREATE_CLARIFYING_QUESTIONS_TABLE,
    CREATE_CLARIFYING_QUESTIONS_INDEXES,
    CREATE_SCHEMA_VERSION_TABLE,
]


def get_init_schema_sql() -> str:
    """
    Get complete SQL for initializing the database schema.

    Returns:
        str: All CREATE TABLE and CREATE INDEX statements concatenated
    """
    return "\n\n".join(ALL_TABLES)
