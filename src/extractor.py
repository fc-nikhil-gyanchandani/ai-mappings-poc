import pandas as pd
import logging
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from datetime import datetime, timezone
from io import StringIO
import argparse
import sys
from pathlib import Path
import yaml
import json
from typing import Dict, Any


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class Extractor:
    """
    A simple, mapping-driven extractor for the Extract & Stage model.
    This class focuses purely on extraction with zero complex transformation logic.
    """

    def __init__(self, file_path: str, mapping_config: dict):
        """
        Initialize the Extractor with a file path and mapping configuration.
        
        Args:
            file_path: Path to the source file to extract data from
            mapping_config: Dictionary containing source type and column mappings
        """
        self.file_path = file_path
        self.config = mapping_config

    def extract(self) -> pd.DataFrame:
        """
        Main entry point for extraction. Delegates to appropriate extraction method
        based on source type, then adds static columns and standard metadata columns.
        
        Returns:
            DataFrame with extracted and mapped data plus metadata
        """
        source_type = self.config.get('source_type')
        
        # If source_type is not in config, infer from file extension
        if not source_type:
            file_ext = Path(self.file_path).suffix.lower()
            if file_ext == '.csv':
                source_type = 'csv'
            elif file_ext == '.json':
                source_type = 'json'
            elif file_ext in ['.html', '.htm']:
                source_type = 'html'
            logging.info(f"Inferred source_type as '{source_type}' from file extension.")

        logging.info(f"Starting extraction from: {self.file_path} (type: {source_type})")
        
        # Delegate to appropriate extraction method
        if source_type == 'csv':
            df = self._extract_from_csv()
        elif source_type == 'html':
            df = self._extract_from_html()
        elif source_type == 'json':
            df = self._extract_from_json()
        else:
            raise ValueError(f"Unsupported source_type: '{source_type}'")
        
        # Add static columns from config (e.g., destination_country_iso)
        static_columns = self.config.get('static_columns', {})
        for col_name, value in static_columns.items():
            logging.info(f"Adding static column '{col_name}' with value '{value}'")
            df[col_name] = value
        
        # Add standard metadata columns
        df['source_file'] = self.file_path
        df['extraction_timestamp'] = datetime.now(timezone.utc)
        
        logging.info(f"Extraction complete. Extracted {len(df)} rows with {len(df.columns)} columns")
        return df

    def _extract_from_csv(self) -> pd.DataFrame:
        """
        Extract data from CSV file. Handles simple column renaming and
        concatenates data from multiple source columns that map to a
        single destination column.
        
        Returns:
            DataFrame with mapped and concatenated data.
        """
        logging.info("Extracting from CSV file with concatenation for duplicate mappings")
        
        df = pd.read_csv(self.file_path, dtype=str)
        logging.info(f"Read CSV with {len(df)} rows and columns: {list(df.columns)}")
        
        column_mappings = self.config.get('mapping', {})
        
        # Invert mappings to group source columns by destination
        inverted_mappings = {}
        for source, dest in column_mappings.items():
            if dest is None or source not in df.columns:
                continue
            if dest not in inverted_mappings:
                inverted_mappings[dest] = []
            inverted_mappings[dest].append(source)
        
        mapped_df = pd.DataFrame(index=df.index)
        
        # Process mappings
        for dest, sources in inverted_mappings.items():
            if len(sources) == 1:
                # Simple one-to-one mapping
                mapped_df[dest] = df[sources[0]]
            else:
                # Many-to-one mapping: concatenate source columns
                logging.info(f"Concatenating {sources} -> '{dest}'")
                # Fill NaNs, convert to string, join with spaces, and strip trailing whitespace
                mapped_df[dest] = df[sources].fillna('').astype(str).agg(' '.join, axis=1).str.strip()

        logging.info(f"CSV extraction complete. Mapped columns: {list(mapped_df.columns)}")
        return mapped_df

    def _extract_from_json(self) -> pd.DataFrame:
        """
        Extract data from a JSON file. Handles nested JSON by normalizing it.
        Also handles concatenating data from multiple source columns that map 
        to a single destination column.
        
        Returns:
            DataFrame with renamed and filtered columns
        """
        logging.info("Extracting from JSON file with concatenation for duplicate mappings")
        
        # Read JSON and normalize it to handle nested structures
        df = pd.read_json(self.file_path, lines=True) # Assuming JSONL format

        logging.info(f"Read JSON with {len(df)} rows and columns: {list(df.columns)}")
        
        column_mappings = self.config.get('mapping', {})
        
        # Invert mappings to group source columns by destination
        inverted_mappings = {}
        for source, dest in column_mappings.items():
            if dest is None or source not in df.columns:
                continue
            if dest not in inverted_mappings:
                inverted_mappings[dest] = []
            inverted_mappings[dest].append(source)
        
        mapped_df = pd.DataFrame(index=df.index)
        
        # Process mappings
        for dest, sources in inverted_mappings.items():
            if len(sources) == 1:
                # Simple one-to-one mapping
                mapped_df[dest] = df[sources[0]]
            else:
                # Many-to-one mapping: concatenate source columns
                logging.info(f"Concatenating {sources} -> '{dest}'")
                mapped_df[dest] = df[sources].fillna('').astype(str).agg(' '.join, axis=1).str.strip()

        logging.info(f"JSON extraction complete. Mapped columns: {list(mapped_df.columns)}")
        return mapped_df

    def _extract_from_html(self) -> pd.DataFrame:
        """
        Extract data from HTML file using Markdown conversion strategy.
        Converts HTML tables to Markdown, then parses as delimited text.
        Supports one-to-many column mappings.
        
        Returns:
            DataFrame with extracted and mapped data from all tables
        """
        logging.info("Extracting from HTML file using Markdown conversion strategy")
        
        # Read HTML file
        with open(self.file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # Parse HTML with BeautifulSoup
        soup = BeautifulSoup(html_content, 'lxml')
        
        # Find all tables
        tables = soup.find_all('table')
        logging.info(f"Found {len(tables)} table(s) in HTML")
        
        if not tables:
            raise ValueError("No tables found in HTML file")
        
        all_dataframes = []
        
        # Process each table
        for idx, table in enumerate(tables):
            logging.info(f"Processing table {idx + 1}/{len(tables)}")
            
            # Convert table HTML to Markdown
            table_html = str(table)
            markdown_text = md(table_html, heading_style="ATX")
            
            # Parse Markdown table using pandas
            # Markdown tables use | as delimiter
            try:
                # Read the markdown table - it's pipe-delimited
                df = pd.read_csv(
                    StringIO(markdown_text),
                    sep='|',
                    skipinitialspace=True,
                    dtype=str
                )
                
                # Clean up column names (remove leading/trailing whitespace and empty columns)
                df.columns = df.columns.str.strip()
                
                # Remove empty columns that sometimes appear at edges of markdown tables
                df = df.loc[:, df.columns != '']
                
                # Remove the separator row if it exists (usually row 0 with dashes)
                if len(df) > 0 and df.iloc[0].astype(str).str.contains('---').any():
                    df = df.iloc[1:].reset_index(drop=True)
                
                # Remove rows that are completely empty or contain only separators
                df = df.dropna(how='all')
                df = df[~df.astype(str).apply(lambda row: row.str.contains('---').all(), axis=1)]
                df = df.reset_index(drop=True)
                
                logging.info(f"Parsed table with {len(df)} rows and columns: {list(df.columns)}")
                
                # Get column header mappings from config
                column_header_mappings = self.config.get('column_header_mappings', {})
                
                # Apply column mappings and handle one-to-many mappings
                new_df_data = {}
                
                for source_header, canonical_cols in column_header_mappings.items():
                    if source_header not in df.columns:
                        logging.warning(f"Source header '{source_header}' not found in table columns")
                        continue
                    
                    # Handle both single column and list of columns (one-to-many mapping)
                    if isinstance(canonical_cols, list):
                        # One-to-many: Copy source data to multiple canonical columns
                        for canonical_col in canonical_cols:
                            new_df_data[canonical_col] = df[source_header].copy()
                            logging.info(f"Mapped '{source_header}' -> '{canonical_col}' (duplicate)")
                    else:
                        # One-to-one: Simple mapping
                        new_df_data[canonical_cols] = df[source_header].copy()
                        logging.info(f"Mapped '{source_header}' -> '{canonical_cols}'")
                
                # Create new DataFrame with mapped columns
                mapped_df = pd.DataFrame(new_df_data)
                all_dataframes.append(mapped_df)
                
            except Exception as e:
                logging.warning(f"Could not parse table {idx + 1}: {e}")
                continue
        
        if not all_dataframes:
            raise ValueError("No valid tables could be parsed from HTML")
        
        # Concatenate all table DataFrames
        final_df = pd.concat(all_dataframes, ignore_index=True)
        logging.info(f"Concatenated {len(all_dataframes)} table(s) into {len(final_df)} total rows")
        
        return final_df


def setup_logging():
    """Sets up basic logging configuration."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_config(path: Path) -> Dict[str, Any]:
    """Loads a configuration file (JSON or YAML) and returns its contents."""
    if path.suffix.lower() == '.json':
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    else:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

def run_standalone_extraction(country_code: str, project_root: Path):
    """
    Runs only the extraction stage for a specific country.
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("Starting STANDALONE EXTRACTION for country: %s", country_code)
    logger.info("=" * 80)

    # 1. Load Main Configuration
    config_path = project_root / "config" / "main_config.yaml"
    logger.info("Loading main config from %s", config_path)
    cfg = load_config(config_path)

    # 2. Get Base Directory Paths - Hardcode input to preprocessed
    base_input_dir = project_root / "data" / "preprocessed" # Changed from config
    base_output_dir = project_root / cfg.get("paths", {}).get("output_data_dir", "data/output/")
    mappings_dir = project_root / cfg.get("paths", {}).get("mappings_dir", "config/mappings/")

    # 3. Construct Country-Specific Paths
    country_input_dir = base_input_dir / country_code
    country_canonical_dir = base_output_dir / country_code / "canonical"
    
    # Try .yaml first, then .json for mappings
    country_mapping_path = mappings_dir / country_code / "mappings.yaml"
    if not country_mapping_path.exists():
        country_mapping_path = mappings_dir / country_code / "mappings.json"

    # 4. Ensure Output Directory Exists
    country_canonical_dir.mkdir(parents=True, exist_ok=True)

    # 5. Load Country Mapping File
    if not country_mapping_path.exists():
        logger.error("Mapping file not found for country %s at %s (tried .yaml and .json)", country_code, country_mapping_path.parent)
        return

    logger.info("Loading mapping configuration from %s", country_mapping_path)
    country_mappings = load_config(country_mapping_path)

    # 6. Process Each Source File in the Mapping
    for source_file, value in country_mappings.items():
        if not isinstance(value, dict) or not value:
            continue
        
        # The actual config is nested one level down
        inner_key = list(value.keys())[0]
        mapping_config = value[inner_key]

        logger.info("-" * 50)
        logger.info("Processing source file: %s", source_file)

        input_file_path = country_input_dir / source_file
        if not input_file_path.exists():
            logger.error("Input file not found: %s", input_file_path)
            continue

        try:
            # 7. Instantiate Extractor and Extract Data
            extractor = Extractor(str(input_file_path), mapping_config)
            canonical_df = extractor.extract()
            logger.info("Extraction complete: %d rows, %d columns", len(canonical_df), len(canonical_df.columns))

            # 8. Save Canonical Data
            output_filename = Path(source_file).stem + '.parquet'
            output_path = country_canonical_dir / output_filename
            canonical_df.to_parquet(output_path, index=False)
            logger.info("Successfully wrote %d canonical rows to %s", len(canonical_df), output_path)

        except Exception as e:
            logger.error("Failed to process source file %s: %s", source_file, e, exc_info=True)
            continue

    logger.info("=" * 80)
    logger.info("Standalone extraction finished for country: %s", country_code)
    logger.info("=" * 80)


if __name__ == "__main__":
    # Add project root to Python path to enable imports from src, config etc.
    project_root_path = Path(__file__).resolve().parent.parent
    if str(project_root_path) not in sys.path:
        sys.path.insert(0, str(project_root_path))

    setup_logging()
    
    parser = argparse.ArgumentParser(
        description="Run only the EXTRACT stage of the ETL pipeline."
    )
    parser.add_argument(
        '-c', '--country',
        type=str,
        required=True,
        help='Country code to process (e.g., CA, AU).'
    )
    
    args = parser.parse_args()
    
    run_standalone_extraction(args.country, project_root_path)

