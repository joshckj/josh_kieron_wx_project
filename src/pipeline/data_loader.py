import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.utils.config_loader import PROJECT_ROOT

# Writes status messages that show which file they came from.
logger = logging.getLogger(__name__)

# Name of the small table that remembers what the CSV looked like at the last load.
BUILD_INFO_TABLE = "_build_info"


# Loads the CSV into a database and reads it back out.
class DataLoader:

    # Stores the settings. Returns nothing.
    def __init__(
        self,
        csv_path: str,
        db_path: str,
        table_name: str = "machine_readings",
        chunksize: int = 20_000,
        timestamp_column: str = "timestamp",
        # Columns that must exist; None means "don't check".
        required_columns: Optional[List[str]] = None,
    ) -> None:
        # Turn the text locations into path objects.
        csv_p = Path(csv_path)
        db_p = Path(db_path)
        # Keep full paths as they are; put the project folder in front of short ones.
        self.csv_path = csv_p if csv_p.is_absolute() else PROJECT_ROOT / csv_p
        self.db_path = db_p if db_p.is_absolute() else PROJECT_ROOT / db_p
        # Save the remaining settings for the other methods to use.
        self.table_name = table_name
        self.chunksize = chunksize
        self.timestamp_column = timestamp_column
        # If none were given (None), use an empty list.
        self.required_columns = list(required_columns or [])
        # Scratch table: data loads here first, then replaces the real table if all goes well.
        self._tmp_table = f"{table_name}_tmp"

    # Lets you create a loader with DataLoader.from_config(...).
    @classmethod
    def from_config(cls, config: dict) -> "DataLoader":
        # Take the "data" section of the settings (errors if missing).
        data_cfg = config["data"]
        # Returns a new DataLoader. Optional settings fall back to defaults if not listed.
        return cls(
            csv_path=data_cfg["csv_path"],
            db_path=data_cfg["db_path"],
            table_name=data_cfg.get("table_name", "machine_readings"),
            chunksize=data_cfg.get("csv_chunksize", 20_000),
            timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
            required_columns=data_cfg.get("required_columns"),
        )

    # Returns True if the table exists, False if not.
    def _table_exists(self, conn: sqlite3.Connection, name: str) -> bool:
        # Look the name up in the database's list of tables ("?" is filled in with name).
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        # A match means it exists; None means it doesn't.
        return row is not None

    # Returns the CSV's fingerprint: (last edited time, size in bytes).
    def _csv_signature(self) -> tuple:
        # Get the file's details from the operating system (errors if the CSV is missing).
        stat = self.csv_path.stat()
        # If either number changes later, the file has changed.
        return (stat.st_mtime, stat.st_size)

    # Returns True if the table must be rebuilt, False if it can be reused.
    def _is_stale(self, conn: sqlite3.Connection) -> bool:
        # No data table yet: rebuild.
        if not self._table_exists(conn, self.table_name):
            return True
        # No saved notes about the CSV: can't trust the data, so rebuild.
        if not self._table_exists(conn, BUILD_INFO_TABLE):
            return True

        # Get the CSV edit time and size saved at the last load (None if there are none).
        row = conn.execute(
            f"SELECT csv_mtime, csv_size FROM {BUILD_INFO_TABLE} WHERE table_name=?",
            (self.table_name,),
        ).fetchone()
        # True (rebuild) if there are no saved notes or the CSV has changed since.
        # False (reuse) if the notes match the CSV exactly.
        return row is None or tuple(row) != self._csv_signature()

    # Returns nothing if all required columns exist; raises an error if any are missing.
    def _validate_columns(self, conn: sqlite3.Connection) -> None:
        # Nothing required, so nothing to check.
        if not self.required_columns:
            return

        # Get one row per column in the table.
        rows = conn.execute(f'PRAGMA table_info("{self.table_name}")').fetchall()
        # Keep just the column names.
        present = {row[1] for row in rows}
        # List the required columns that are not in the table.
        missing = [col for col in self.required_columns if col not in present]
        # Stop with an error naming the missing columns and the ones found.
        if missing:
            raise ValueError(
                f"Dataset {self.csv_path} is missing required column(s): {missing}. "
                f"Columns found: {sorted(present)}"
            )

    # Copies the CSV into the scratch table. Returns the number of rows loaded.
    def _load_csv_into_tmp(self, conn: sqlite3.Connection) -> int:
        # Remove any leftover scratch table from a failed run.
        conn.execute(f'DROP TABLE IF EXISTS "{self._tmp_table}"')
        # Running total of rows loaded.
        rows = 0
        # Read the CSV a slice at a time so a big file doesn't fill up memory.
        for chunk in pd.read_csv(self.csv_path, chunksize=self.chunksize):
            # Add this slice to the scratch table (no extra row-number column).
            chunk.to_sql(self._tmp_table, conn, if_exists="append", index=False)
            rows += len(chunk)
        # Total rows loaded (0 if the CSV had no data rows).
        return rows

    # Makes the scratch table the real one. Returns nothing; raises an error if it fails.
    def _swap_in_tmp(self, conn: sqlite3.Connection) -> None:
        # Start an all-or-nothing bundle: every step below happens, or none do.
        conn.execute("BEGIN")
        try:
            # Remove the old table, then rename the scratch table to take its place.
            conn.execute(f'DROP TABLE IF EXISTS "{self.table_name}"')
            conn.execute(f'ALTER TABLE "{self._tmp_table}" RENAME TO "{self.table_name}"')
            # Create the notes table if it isn't there yet.
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {BUILD_INFO_TABLE} "
                "(table_name TEXT PRIMARY KEY, csv_mtime REAL, csv_size INTEGER)"
            )
            # Save the CSV's current edit time and size (replaces any older note).
            conn.execute(
                f"INSERT OR REPLACE INTO {BUILD_INFO_TABLE} VALUES (?, ?, ?)",
                (self.table_name, *self._csv_signature()),
            )
            # Everything worked: make the changes permanent.
            conn.execute("COMMIT")
        except Exception:
            # Something failed: undo all steps so the old table is kept, then raise the error.
            conn.execute("ROLLBACK")
            raise

    # Loads the CSV into the database if needed. Returns nothing; raises an error if it fails.
    def build_database(self, overwrite: bool = False) -> None:
        # Stop with an error if the CSV doesn't exist.
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        # Create the database's folder if it isn't there.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Open the database and make sure it gets closed afterwards.
        with closing(sqlite3.connect(self.db_path)) as conn:
            # Data is current and no forced rebuild: reuse it and return.
            if not overwrite and not self._is_stale(conn):
                logger.info("Table '%s' is up to date, skipping build.", self.table_name)
                return

            try:
                # Load the CSV into the scratch table, then swap it in as the real one.
                rows = self._load_csv_into_tmp(conn)
                self._swap_in_tmp(conn)
            except Exception:
                # Failed: delete the half-built scratch table, then raise the error.
                conn.execute(f'DROP TABLE IF EXISTS "{self._tmp_table}"')
                raise
            logger.info("Loaded %d rows into %s.", rows, self.db_path)

    # Returns the data as a DataFrame (a table of rows and columns).
    def load(self, query: Optional[str] = None) -> pd.DataFrame:
        # Build or refresh the database first (does nothing if it's already current).
        self.build_database()
        # With no custom SQL, get the whole table.
        query = query or f'SELECT * FROM "{self.table_name}"'
        with closing(sqlite3.connect(self.db_path)) as conn:
            # Raise an error now if required columns are missing.
            self._validate_columns(conn)
            # Run the SQL and get the results as a DataFrame.
            df = pd.read_sql_query(query, conn)

        # Dates come back from SQLite as text, so convert them (skipped if the column isn't there).
        if self.timestamp_column in df.columns:
            df[self.timestamp_column] = pd.to_datetime(df[self.timestamp_column])
        logger.info("Loaded %d rows, %d columns.", *df.shape)
        # Empty if the query matched no rows, but the column names are still there.
        return df
