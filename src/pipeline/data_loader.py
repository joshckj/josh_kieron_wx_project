"""Data ingestion: build a SQLite database from the raw CSV and read it back.

The CSV is loaded into SQLite once (``build_database``); every later run reads
the data with SQL (``load``) instead of touching the CSV again.

The build is safe against two problems:
  * Interrupted builds: rows go into a temporary table that only replaces the
    real table once every chunk has loaded, so a crash never leaves a
    half-filled table behind.
  * Stale data: the CSV's modified time and size are stored in a small
    ``_build_info`` table, so the database is rebuilt automatically if the CSV
    changes.
"""
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.utils.config_loader import PROJECT_ROOT

logger = logging.getLogger(__name__)

# Small table that remembers which CSV version each data table was built from.
BUILD_INFO_TABLE = "_build_info"


class DataLoader:
    """Ingests machine readings from a SQLite database.

    Args:
        csv_path: Path to the raw CSV file.
        db_path: Path of the SQLite database file (created if missing).
        table_name: Table that holds the readings.
        chunksize: Rows per insert when building the database.
        timestamp_column: Column parsed as datetime when loading.
        required_columns: Columns that must exist in the dataset. ``load``
            raises a ``ValueError`` listing any that are missing. Extra columns
            are always allowed. Leave as None to skip the check.
    """

    def __init__(
        self,
        csv_path: str,
        db_path: str,
        table_name: str = "machine_readings",
        chunksize: int = 20_000,
        timestamp_column: str = "timestamp",
        required_columns: Optional[List[str]] = None,
    ) -> None:
        # Turn the text paths into Path objects.
        csv_p = Path(csv_path)
        db_p = Path(db_path)
        # is_absolute() is True for a full path (e.g. "C:/data/x.csv" or "/app/x.csv"),
        # which is kept as it is. A relative path (e.g. "data/x.csv") gets PROJECT_ROOT
        # put in front, so it works from any folder ("/" joins Path pieces, not divide).
        self.csv_path = csv_p if csv_p.is_absolute() else PROJECT_ROOT / csv_p
        self.db_path = db_p if db_p.is_absolute() else PROJECT_ROOT / db_p
        # These are stored as they are, for the other methods to use later.
        self.table_name = table_name
        self.chunksize = chunksize
        self.timestamp_column = timestamp_column
        # "None or []" gives [], so this is always a list (empty means skip the check).
        self.required_columns = list(required_columns or [])
        # Rows are loaded here first, then swapped in once the load succeeds.
        self._tmp_table = f"{table_name}_tmp"

    @classmethod
    def from_config(cls, config: dict) -> "DataLoader":
        """Create a loader from the ``data`` section of config.yaml.

        This is an alternative constructor. ``@classmethod`` lets it be called on
        the class (``DataLoader.from_config(config)``) before any object exists.

        Args:
            config: The full config dictionary (needs a ``data`` section).

        Returns:
            A new ``DataLoader`` built from the config values.
        """
        data_cfg = config["data"]
        # cls is the class itself (DataLoader), so cls(...) creates a new object and
        # runs __init__. .get(key, default) uses the default if the key is missing.
        # Note the config key is "csv_chunksize" but the parameter is "chunksize".
        return cls(
            csv_path=data_cfg["csv_path"],
            db_path=data_cfg["db_path"],
            table_name=data_cfg.get("table_name", "machine_readings"),
            chunksize=data_cfg.get("csv_chunksize", 20_000),
            timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
            required_columns=data_cfg.get("required_columns"),
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _table_exists(self, conn: sqlite3.Connection, name: str) -> bool:
        """Return True if a table called ``name`` exists in the database."""
        # sqlite_master is SQLite's built-in list of everything in the database.
        # "?" is a placeholder filled by (name,), the one-item tuple of values.
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        # fetchone() gives one row, or None if nothing matched.
        return row is not None

    def _csv_signature(self) -> tuple:
        """Fingerprint of the CSV (modified time, size) used to detect changes."""
        stat = self.csv_path.stat()  # file info from the operating system
        # st_mtime = last modified time (seconds), st_size = size in bytes.
        return (stat.st_mtime, stat.st_size)

    def _is_stale(self, conn: sqlite3.Connection) -> bool:
        """Return True if the table is missing or was built from a different CSV."""
        if not self._table_exists(conn, self.table_name):
            return True
        if not self._table_exists(conn, BUILD_INFO_TABLE):
            return True  # built before we tracked the CSV, so rebuild to be safe

        # Get the CSV fingerprint saved at the last build (None if there is no record).
        row = conn.execute(
            f"SELECT csv_mtime, csv_size FROM {BUILD_INFO_TABLE} WHERE table_name=?",
            (self.table_name,),
        ).fetchone()
        # Stale if there is no record, or the saved fingerprint differs from the CSV now.
        # "or" stops at the first True, so tuple(row) is never run when row is None.
        return row is None or tuple(row) != self._csv_signature()

    def _validate_columns(self, conn: sqlite3.Connection) -> None:
        """Raise a clear error if any required column is missing from the table.

        Checks the table itself (not the query result), so a query that selects
        only some columns still passes as long as the dataset has them all.
        """
        if not self.required_columns:
            return

        # PRAGMA table_info returns one row per column; index 1 is the name.
        # fetchall() returns every row (one per column), not just the first.
        rows = conn.execute(f'PRAGMA table_info("{self.table_name}")').fetchall()
        # Set of the column names that exist, e.g. {"timestamp", "machine_id", ...}.
        present = {row[1] for row in rows}
        # Required columns that are not in the table (an empty list means all found).
        missing = [col for col in self.required_columns if col not in present]
        if missing:  # a non-empty list counts as True
            raise ValueError(
                f"Dataset {self.csv_path} is missing required column(s): {missing}. "
                f"Columns found: {sorted(present)}"
            )

    def _load_csv_into_tmp(self, conn: sqlite3.Connection) -> int:
        """Stream the CSV into the temporary table chunk by chunk.

        Returns the number of rows loaded.
        """
        conn.execute(f'DROP TABLE IF EXISTS "{self._tmp_table}"')  # clear leftovers
        rows = 0  # running total of rows loaded
        # With chunksize, read_csv gives DataFrames of up to chunksize rows at a time,
        # so the whole CSV is never held in memory at once.
        for chunk in pd.read_csv(self.csv_path, chunksize=self.chunksize):
            # pandas commits once per chunk, which keeps inserts fast.
            # if_exists="append" creates the table on the first chunk, then adds rows.
            # index=False stops the DataFrame row numbers being saved as a column.
            chunk.to_sql(self._tmp_table, conn, if_exists="append", index=False)
            rows += len(chunk)  # len(chunk) = number of rows in this chunk
        return rows

    def _swap_in_tmp(self, conn: sqlite3.Connection) -> None:
        """Replace the real table with the temporary one in a single transaction."""
        # BEGIN starts a transaction: the steps below all succeed or all get undone.
        conn.execute("BEGIN")
        try:
            # 1. Remove the old table, 2. give the temporary table the real name.
            conn.execute(f'DROP TABLE IF EXISTS "{self.table_name}"')
            conn.execute(f'ALTER TABLE "{self._tmp_table}" RENAME TO "{self.table_name}"')
            # 3. Make the record-keeping table if it does not exist yet.
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {BUILD_INFO_TABLE} "
                "(table_name TEXT PRIMARY KEY, csv_mtime REAL, csv_size INTEGER)"
            )
            # 4. Save the CSV fingerprint. "*" unpacks (mtime, size) into two values, so
            # the three "?" get (table name, mtime, size). REPLACE overwrites an old row.
            conn.execute(
                f"INSERT OR REPLACE INTO {BUILD_INFO_TABLE} VALUES (?, ?, ?)",
                (self.table_name, *self._csv_signature()),
            )
            conn.execute("COMMIT")  # make all four steps permanent
        except Exception:
            conn.execute("ROLLBACK")  # keep the old table if the swap fails
            raise

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def build_database(self, overwrite: bool = False) -> None:
        """Load the CSV into the SQLite table.

        Skipped when the table already exists and the CSV has not changed,
        unless ``overwrite`` is True.

        Raises:
            FileNotFoundError: If the CSV does not exist.
        """
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # closing() makes sure the file is released (matters on Windows).
        with closing(sqlite3.connect(self.db_path)) as conn:
            if not overwrite and not self._is_stale(conn):
                logger.info("Table '%s' is up to date, skipping build.", self.table_name)
                return

            try:
                rows = self._load_csv_into_tmp(conn)
                self._swap_in_tmp(conn)
            except Exception:
                # Drop the partial table so the next run starts clean.
                conn.execute(f'DROP TABLE IF EXISTS "{self._tmp_table}"')
                raise
            logger.info("Loaded %d rows into %s.", rows, self.db_path)

    def load(self, query: Optional[str] = None) -> pd.DataFrame:
        """Read readings from SQLite into a DataFrame.

        Args:
            query: Optional SQL to run. Defaults to selecting the whole table.

        Raises:
            ValueError: If a required column is missing from the dataset.
        """
        self.build_database()  # no-op if the database is already up to date
        # "query or ..." uses the default query when query is None.
        query = query or f'SELECT * FROM "{self.table_name}"'
        with closing(sqlite3.connect(self.db_path)) as conn:
            self._validate_columns(conn)  # fail early with a clear message
            df = pd.read_sql_query(query, conn)  # run the SQL, get a DataFrame

        # SQLite stores timestamps as text, so convert back to datetime.
        # The "in df.columns" check skips this if a custom query left the column out.
        if self.timestamp_column in df.columns:
            df[self.timestamp_column] = pd.to_datetime(df[self.timestamp_column])
        # df.shape is (rows, columns); "*" unpacks it into the two %d placeholders.
        logger.info("Loaded %d rows, %d columns.", *df.shape)
        return df
