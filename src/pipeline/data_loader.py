import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.utils.config_loader import PROJECT_ROOT

# A message-writer named after this file, so log messages show where they came from.
logger = logging.getLogger(__name__)

# Name of the small "notes" table that remembers what the CSV looked like when we loaded it.
BUILD_INFO_TABLE = "_build_info"


# A "DataLoader" is a worker that loads the CSV into a database and reads it back out.
class DataLoader:

    # Runs once when a DataLoader is created; it only stores settings, so it returns nothing.
    def __init__(
        self,
        # Where the raw CSV file is.
        csv_path: str,
        # Where the database file is (or will be created).
        db_path: str,
        # Name of the table inside the database; defaults to "machine_readings".
        table_name: str = "machine_readings",
        # How many CSV rows to handle at a time; defaults to 20,000.
        chunksize: int = 20_000,
        # Which column holds dates/times; defaults to "timestamp".
        timestamp_column: str = "timestamp",
        # Columns that must exist; None means "don't check".
        required_columns: Optional[List[str]] = None,
    ) -> None:
        # Turn the plain-text CSV location into a proper "path" object Python can work with.
        csv_p = Path(csv_path)
        # Do the same for the database location.
        db_p = Path(db_path)
        # A full address (e.g. "C:/data/x.csv") is kept; a short one gets the project folder
        # put in front so it works wherever you run from.
        self.csv_path = csv_p if csv_p.is_absolute() else PROJECT_ROOT / csv_p
        # Same full-or-short address rule for the database file.
        self.db_path = db_p if db_p.is_absolute() else PROJECT_ROOT / db_p
        # Remember the table name so other methods can use it later.
        self.table_name = table_name
        # Remember how many rows to read per slice.
        self.chunksize = chunksize
        # Remember which column holds the dates/times.
        self.timestamp_column = timestamp_column
        # Remember the required columns; if none were given (None) use an empty list.
        self.required_columns = list(required_columns or [])
        # A scratch table name: data goes here first, and is swapped in only if all goes well.
        self._tmp_table = f"{table_name}_tmp"

    # Lets you call DataLoader.from_config(...) directly, without making a loader first.
    @classmethod
    def from_config(cls, config: dict) -> "DataLoader":
        # Pull out just the "data" section of the settings (errors if it is missing).
        data_cfg = config["data"]
        # Build and return a ready-to-use DataLoader from those settings.
        return cls(
            # Required setting: where the CSV is (errors if missing).
            csv_path=data_cfg["csv_path"],
            # Required setting: where the database is (errors if missing).
            db_path=data_cfg["db_path"],
            # Optional: table name, falling back to "machine_readings" if not in the settings.
            table_name=data_cfg.get("table_name", "machine_readings"),
            # Optional: rows per slice (the settings call it "csv_chunksize"), default 20,000.
            chunksize=data_cfg.get("csv_chunksize", 20_000),
            # Optional: date/time column name, default "timestamp".
            timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
            # Optional: required columns, or None if the settings don't list any.
            required_columns=data_cfg.get("required_columns"),
        )

    # Checks if a table exists. Returns True if it's there, False if not.
    def _table_exists(self, conn: sqlite3.Connection, name: str) -> bool:
        # Ask the database's built-in "contents page" whether a table with this name is listed.
        # The "?" is filled in safely with the name, so odd characters can't break the query.
        row = conn.execute(
            # The question being asked: "is there a table with this name?"
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            # The name that replaces the "?" above.
            (name,),
        # Take the first matching entry, or None if nothing matched.
        ).fetchone()
        # True -> the table is there (we found an entry). False -> it is not there.
        return row is not None

    # Gets the CSV's "fingerprint". Returns a pair: (last edited time, size in bytes).
    def _csv_signature(self) -> tuple:
        # Ask the operating system for the CSV's details (doesn't read the contents).
        # Errors out if the CSV doesn't exist.
        stat = self.csv_path.stat()
        # Returns something like (1700000000.0, 52000). If either number changes later, the
        # file has changed.
        return (stat.st_mtime, stat.st_size)

    # Decides if the table is out of date. Returns True = rebuild it, False = reuse it.
    def _is_stale(self, conn: sqlite3.Connection) -> bool:
        # Is our data table in the database at all? If not, there is nothing to reuse.
        # Returns True (out of date) -> the table must be built from scratch.
        if not self._table_exists(conn, self.table_name):
            return True
        # Is the "notes" table there? It records what the CSV looked like when we loaded it.
        # Returns True (out of date) -> no notes means we can't trust the data, so rebuild.
        if not self._table_exists(conn, BUILD_INFO_TABLE):
            return True

        # Look up our saved notes: the CSV's last-edited time and file size from the last load.
        # "row" is either that pair of values, or None if we never wrote notes for this table.
        row = conn.execute(
            # Ask for the saved edit time and size for this table.
            f"SELECT csv_mtime, csv_size FROM {BUILD_INFO_TABLE} WHERE table_name=?",
            # The table name that replaces the "?" above.
            (self.table_name,),
        # Take the first matching entry, or None if there isn't one.
        ).fetchone()
        # Compare the saved notes with the CSV as it is right now, and answer one of three ways:
        #   True  -> no notes found (row is None), so rebuild.
        #   True  -> notes exist but the edit time or size changed, so the CSV was modified: rebuild.
        #   False -> notes match the CSV exactly, so nothing changed: reuse the table.
        # (If row is None, Python stops early, so the second check is never run on empty data.)
        return row is None or tuple(row) != self._csv_signature()

    # Checks the table has every required column. Returns nothing if fine; raises an error if not.
    def _validate_columns(self, conn: sqlite3.Connection) -> None:
        # No required columns were listed, so there is nothing to check.
        # Returns None (nothing) and the check passes.
        if not self.required_columns:
            return

        # Ask the database to describe the table: one row per column (name, type, etc.).
        # fetchall() collects all of those rows, not just the first one.
        rows = conn.execute(f'PRAGMA table_info("{self.table_name}")').fetchall()
        # Keep only the column names (the 2nd item in each row), e.g. {"timestamp", "machine_id"}.
        present = {row[1] for row in rows}
        # Make a list of required columns that are NOT in the table (empty list = none missing).
        missing = [col for col in self.required_columns if col not in present]
        # Something is missing: stop with a clear error naming the missing columns and the ones
        # that do exist. Otherwise nothing happens: returns None and the check passes.
        if missing:
            raise ValueError(
                # First part of the error: which file and which columns are missing.
                f"Dataset {self.csv_path} is missing required column(s): {missing}. "
                # Second part: the columns that were found, in A-Z order, to help spot typos.
                f"Columns found: {sorted(present)}"
            )

    # Copies the CSV into the scratch table. Returns the number of rows loaded (a whole number).
    def _load_csv_into_tmp(self, conn: sqlite3.Connection) -> int:
        # Delete any half-finished scratch table left behind by an earlier failed run.
        conn.execute(f'DROP TABLE IF EXISTS "{self._tmp_table}"')
        # A counter for how many rows we've loaded so far, starting at zero.
        rows = 0
        # Read the CSV in slices (e.g. 20,000 rows at a time) instead of all at once,
        # so a huge file doesn't use up all the computer's memory.
        for chunk in pd.read_csv(self.csv_path, chunksize=self.chunksize):
            # Write this slice into the scratch table. "append" creates the table on the first
            # slice and adds to it after. index=False skips pandas' extra row-number column.
            chunk.to_sql(self._tmp_table, conn, if_exists="append", index=False)
            # Add this slice's row count to the running total.
            rows += len(chunk)
        # Returns the total number of rows loaded, e.g. 150000 (0 if the CSV had no data rows).
        return rows

    # Swaps the scratch table in as the real one. Returns nothing; raises an error if it fails.
    def _swap_in_tmp(self, conn: sqlite3.Connection) -> None:
        # Start an "all or nothing" bundle: the steps below either all happen or none do.
        conn.execute("BEGIN")
        # Try the steps; if any fails, jump to the "except" part below.
        try:
            # Step 1: throw away the old table, if there is one.
            conn.execute(f'DROP TABLE IF EXISTS "{self.table_name}"')
            # Step 2: rename the freshly loaded scratch table so it takes the real name.
            conn.execute(f'ALTER TABLE "{self._tmp_table}" RENAME TO "{self.table_name}"')
            # Step 3: create the "notes" table (CSV edit time and size) if it isn't there yet.
            conn.execute(
                # Make the notes table only if it doesn't already exist.
                f"CREATE TABLE IF NOT EXISTS {BUILD_INFO_TABLE} "
                # Its three columns: table name, CSV edit time, CSV size.
                "(table_name TEXT PRIMARY KEY, csv_mtime REAL, csv_size INTEGER)"
            )
            # Step 4: write down the CSV's current edit time and size, replacing any older note.
            # (These notes are what _is_stale checks next time.)
            conn.execute(
                # Save one note, replacing the old one for this table if it exists.
                f"INSERT OR REPLACE INTO {BUILD_INFO_TABLE} VALUES (?, ?, ?)",
                # The three values for the "?"s: table name, then the CSV's edit time and size.
                (self.table_name, *self._csv_signature()),
            )
            # All four steps worked: save them for good. Returns None (nothing).
            conn.execute("COMMIT")
        # Something above failed.
        except Exception:
            # Undo every step so the old table stays untouched.
            conn.execute("ROLLBACK")
            # Pass the error up so the caller knows. Nothing is returned; the error is raised.
            raise

    # Loads the CSV into the database if needed. Returns nothing; raises an error if it fails.
    def build_database(self, overwrite: bool = False) -> None:
        # No CSV file means nothing to load: stop with an error. Otherwise carry on.
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        # Make sure the folder for the database file exists (create it if not; fine if it does).
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Open the database, and guarantee it is closed afterwards (Windows locks open files).
        with closing(sqlite3.connect(self.db_path)) as conn:
            # Skip the work if we weren't told to force a rebuild AND the data is still current.
            if not overwrite and not self._is_stale(conn):
                # Say so in the log: the existing table is being reused.
                logger.info("Table '%s' is up to date, skipping build.", self.table_name)
                # Returns None (nothing): there is nothing left to do.
                return

            # Try the build; if any step fails, jump to the "except" part below.
            try:
                # Load the CSV into the scratch table and remember how many rows went in.
                rows = self._load_csv_into_tmp(conn)
                # Swap the scratch table in as the real one.
                self._swap_in_tmp(conn)
            # Something went wrong during the build.
            except Exception:
                # Delete the half-built scratch table so the next run starts clean.
                conn.execute(f'DROP TABLE IF EXISTS "{self._tmp_table}"')
                # Pass the error up. Nothing is returned; the error is raised.
                raise
            # Success: note how many rows went in. Returns None (nothing).
            logger.info("Loaded %d rows into %s.", rows, self.db_path)

    # Reads the data out of the database. Returns a table (DataFrame) of rows and columns.
    def load(self, query: Optional[str] = None) -> pd.DataFrame:
        # Make sure the database is built and current first (does nothing if it already is).
        self.build_database()
        # If no custom SQL was given, use "get everything from the table".
        query = query or f'SELECT * FROM "{self.table_name}"'
        # Open the database, and guarantee it is closed afterwards.
        with closing(sqlite3.connect(self.db_path)) as conn:
            # Stop early with a clear error if required columns are missing (else carry on).
            self._validate_columns(conn)
            # Run the SQL and get the results as a table (DataFrame) of rows and columns.
            df = pd.read_sql_query(query, conn)

        # SQLite keeps dates as plain text, so turn that column back into real dates/times.
        # Skipped if a custom query left the timestamp column out.
        if self.timestamp_column in df.columns:
            # Convert the text in that column into real date/time values.
            df[self.timestamp_column] = pd.to_datetime(df[self.timestamp_column])
        # Log the table's size, e.g. "Loaded 150000 rows, 12 columns."
        logger.info("Loaded %d rows, %d columns.", *df.shape)
        # Returns the DataFrame (empty, but with column names, if the query matched no rows).
        return df
