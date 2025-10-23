import sys
from pathlib import Path

# Add project root to Python path to enable imports
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import yaml
import json
import pandas as pd
import logging
import argparse
from typing import Dict, Any, List
from src.extractor import Extractor
from src.preprocessor import TariffPreprocessor
from src.transformer import Transformer
from adapter_v2.multi_schema_mapper import MultiSchemaMapper


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML configuration file and return its contents as a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: Path) -> Dict[str, Any]:
    """Load a configuration file (JSON or YAML) and return its contents as a dictionary."""
    if path.suffix.lower() == '.json':
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    else:
        # Default to YAML for .yaml, .yml, or other extensions
        return load_yaml(path)


def enforce_schema(df: pd.DataFrame, schema_path: Path) -> pd.DataFrame:
    """Ensures a DataFrame conforms to the specified canonical schema."""
    if not schema_path.exists():
        logging.warning(f"Schema file not found at {schema_path}. Skipping schema enforcement.")
        return df
        
    schema_config = load_yaml(schema_path)
    # Extract just the column names from the schema format
    schema_columns = [col['name'] for col in schema_config.get('columns', [])]
    
    if not schema_columns:
        logging.warning(f"No columns defined in schema {schema_path}. Skipping schema enforcement.")
        return df

    # Add missing columns with None
    for col in schema_columns:
        if col not in df.columns:
            df[col] = None

    # Reorder and select only schema columns
    final_df = df[schema_columns]
    
    logging.info(f"Schema enforced using {schema_path.name}.")
    return final_df


def run_preprocessing(country_code: str, input_dir: Path, preprocessed_dir: Path):
    """Runs the preprocessing step for a given country."""
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("Starting Preprocessing for country: %s", country_code)
    logger.info("=" * 80)

    preprocessor = TariffPreprocessor(str(input_dir), str(preprocessed_dir))
    results = preprocessor.process_country_directory(country_code)

    if results.get('errors'):
        logger.warning("Preprocessing encountered errors for %s.", country_code)
        for error in results['errors']:
            logger.warning("  - File: %s, Error: %s", error['file'], error['error'])
    
    logger.info("Preprocessing finished for %s.", country_code)
    return results.get('output_files', [])


def run_adapter_and_generate_mappings(country_code: str, preprocessed_country_dir: Path, schemas_dir: Path, country_mapping_path: Path):
    """Runs the adapter to generate mappings for a country."""
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("Starting AI-powered mapping generation for: %s", country_code)
    logger.info("=" * 80)

    # Check for preprocessed files
    preprocessed_files = list(preprocessed_country_dir.glob('*.csv'))
    if not preprocessed_files:
        logger.warning("No preprocessed files found for %s in %s. Skipping mapping generation.", country_code, preprocessed_country_dir)
        return False

    # Run the multi-schema mapper
    # Using gpt-4o-mini for speed and cost-effectiveness
    mapper = MultiSchemaMapper(model="gpt-4o-mini", temperature=0.1)
    
    output_file = country_mapping_path.parent / f"{country_code}_adapter_results.json"

    results = mapper.process_files_with_multiple_schemas(
        data_dir=str(preprocessed_country_dir),
        schema_dir=str(schemas_dir),
        output_file=str(output_file)
    )

    if not results:
        logger.error("Adapter did not return any results for %s.", country_code)
        return False

    # Determine the best schema for each file
    best_schemas = mapper.get_best_schema_per_file()

    # Build the mappings.json structure
    final_mappings = {}
    for file_name, best_schema_info in best_schemas.items():
        best_schema_name = best_schema_info.get("best_schema")
        if not best_schema_name:
            logger.warning("Could not determine best schema for file: %s", file_name)
            continue
            
        # Extract the canonical table name from the schema filename (e.g., canonical_duty_rates.yaml -> canonical_duty_rates)
        canonical_table_name = Path(best_schema_name).stem

        # Get the detailed mapping from the main results
        mapping_details = results.get(file_name, {}).get(best_schema_name, {})
        column_mapping = mapping_details.get("mapping", {})

        if not column_mapping:
            logger.warning("No column mapping found for %s with schema %s", file_name, best_schema_name)
            continue

        final_mappings[file_name] = {
            canonical_table_name: {
                "columns": column_mapping
            }
        }

    # Save the mappings file
    if final_mappings:
        country_mapping_path.parent.mkdir(parents=True, exist_ok=True)
        with open(country_mapping_path, 'w') as f:
            json.dump(final_mappings, f, indent=4)
        logger.info("Successfully generated and saved mappings to %s", country_mapping_path)
        return True
    else:
        logger.error("Failed to generate any valid mappings for %s.", country_code)
        return False


def run_pipeline(countries_to_process: List[str], config_path: Path = None):
    """
    ETL pipeline orchestrator for Extract & Transform model.
    
    Pipeline stages:
    1. Extract: Read raw data files and extract to canonical format (raw data)
    2. Transform: Transform canonical data to staging format (cleaned, parsed data)
    
    Args:
        countries_to_process: List of country codes to process (e.g., ['CA', 'AU'])
        config_path: Optional path to main configuration file
    """
    logger = logging.getLogger(__name__)

    # Load main configuration
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config" / "main_config.yaml"

    logger.info("Loading config from %s", config_path)
    cfg = load_config(config_path)

    # Extract base directory paths
    base_input_dir = Path(cfg.get("paths", {}).get("input_data_dir", "data/input/"))
    base_output_dir = Path(cfg.get("paths", {}).get("output_data_dir", "data/output/"))
    preprocessed_data_dir = Path(cfg.get("paths", {}).get("preprocessed_data_dir", "data/preprocessed/"))
    mappings_dir = Path(cfg.get("paths", {}).get("mappings_dir", "config/mappings/"))
    schemas_dir = Path(cfg.get("paths", {}).get("schemas_dir", "schemas/"))

    # Make paths absolute relative to project root
    if not base_input_dir.is_absolute():
        base_input_dir = project_root / base_input_dir
    if not base_output_dir.is_absolute():
        base_output_dir = project_root / base_output_dir
    if not preprocessed_data_dir.is_absolute():
        preprocessed_data_dir = project_root / preprocessed_data_dir
    if not mappings_dir.is_absolute():
        mappings_dir = project_root / mappings_dir
    if not schemas_dir.is_absolute():
        schemas_dir = project_root / schemas_dir
    
    # Create transformer instance (reused across countries)
    transformer = Transformer()

    # Process each country
    for country_code in countries_to_process:
        logger.info("=" * 80)
        logger.info("Starting Extract & Transform pipeline for country: %s", country_code)
        logger.info("=" * 80)

        # Construct country-specific paths
        country_input_dir = base_input_dir / country_code
        country_preprocessed_dir = preprocessed_data_dir / country_code
        country_canonical_dir = base_output_dir / country_code / "canonical"
        country_staging_dir = base_output_dir / country_code / "staging"
        country_mapping_path = mappings_dir / country_code / "mappings.json"

        # Ensure output directories exist
        country_preprocessed_dir.mkdir(parents=True, exist_ok=True)
        country_canonical_dir.mkdir(parents=True, exist_ok=True)
        country_staging_dir.mkdir(parents=True, exist_ok=True)

        # STAGE 0: PREPROCESSING & MAPPING GENERATION
        run_preprocessing(country_code, base_input_dir, preprocessed_data_dir)
        mappings_generated = run_adapter_and_generate_mappings(country_code, country_preprocessed_dir, schemas_dir, country_mapping_path)

        # If mappings were not generated, skip to the next country
        if not mappings_generated:
            logger.error("Could not generate mappings for %s. Skipping ETL pipeline for this country.", country_code)
            continue

        # Check if mapping file exists for this country
        if not country_mapping_path.exists():
            logger.error("Mapping file not found for country %s at %s", country_code, country_mapping_path)
            continue

        try:
            # Load the country's mapping configuration (JSON format)
            logger.info("Loading mapping configuration from %s", country_mapping_path)
            mappings = load_config(country_mapping_path)

            # Iterate through each source file and canonical table in the mapping
            for source_file, canonical_tables in mappings.items():
                for canonical_table, mapping_config in canonical_tables.items():
                    logger.info("Processing source file: %s -> canonical table: %s", source_file, canonical_table)

                    # =========== STAGE 1: EXTRACT TO CANONICAL ===========
                    logger.info("STAGE 1: Extracting to canonical format...")

                    # Construct full path to input file
                    input_file_path = country_input_dir / source_file

                    if not input_file_path.exists():
                        logger.error("Input file not found: %s", input_file_path)
                        continue

                    # The input for the extractor should now be the preprocessed file
                    preprocessed_file_path = country_preprocessed_dir / source_file
                    if not preprocessed_file_path.exists():
                        logger.error("Preprocessed input file not found: %s", preprocessed_file_path)
                        continue

                    # Instantiate Extractor and extract data
                    extractor = Extractor(str(preprocessed_file_path), mapping_config)
                    canonical_df = extractor.extract()

                    logger.info("Extraction complete: %d rows, %d columns", len(canonical_df), len(canonical_df.columns))

                    # Apply canonical schema enforcement
                    canonical_schema_path = schemas_dir / f"{canonical_table}.yaml"
                    if canonical_schema_path.exists():
                        canonical_df = enforce_schema(canonical_df, canonical_schema_path)
                    else:
                        logger.warning("Canonical schema file not found at %s. Skipping schema enforcement.", canonical_schema_path)

                    # Save canonical data
                    canonical_output_filename = f"{Path(source_file).stem}_{canonical_table}.parquet"
                    canonical_output_path = country_canonical_dir / canonical_output_filename
                    canonical_df.to_parquet(canonical_output_path, index=False)
                    logger.info("Successfully wrote %d canonical rows to %s", len(canonical_df), canonical_output_path)

                    # =========== STAGE 2: TRANSFORM TO STAGING ===========
                    logger.info("STAGE 2: Transforming to staging format...")
                    
                    # The transformer loads the transformation config internally
                    if hasattr(transformer, 'transformation_configs'):
                        canonical_table_transformations = transformer.transformation_configs.get(canonical_table)
                        
                        if canonical_table_transformations:
                            for staging_table, _ in canonical_table_transformations.items():
                                logger.info("Transforming '%s' to '%s'...", canonical_table, staging_table)
                                
                                staging_df = None
                                if staging_table == 'staging_duty_rates':
                                    staging_df = transformer.transform_duty_rates(canonical_df, country_code=country_code)
                                elif staging_table == 'staging_hs_codes':
                                    staging_df = transformer.transform_hs_codes(canonical_df)
                                elif staging_table == 'staging_country_origin_groups':
                                    staging_df = transformer.transform_country_origin_groups(canonical_df)
                                else:
                                    logger.warning("No transformation logic found for staging table: %s", staging_table)
                                    continue
                                
                                if staging_df is not None and not staging_df.empty:
                                    staging_output_path = country_staging_dir / f"{staging_table}.parquet"
                                    staging_df.to_parquet(staging_output_path, index=False)
                                    logger.info("Successfully wrote %d rows for %s to %s", len(staging_df), staging_table, staging_output_path)
                                else:
                                    logger.warning("Transformation to '%s' resulted in an empty or null DataFrame. Skipping save.", staging_table)
                        else:
                            logger.warning("No transformations found for canonical table: '%s'. Skipping transformation.", canonical_table)
                    else:
                        logger.warning("Transformer does not have transformation configs loaded. Skipping transformation stage.")

        except Exception as e:
            logger.error("Failed to process source file %s for country %s: %s", source_file, country_code, e, exc_info=True)
            continue

        logger.info("Completed Extract & Transform pipeline for country: %s", country_code)


if __name__ == "__main__":
    setup_logging()
    
    # Set up command-line argument parsing
    parser = argparse.ArgumentParser(
        description="Run the Extract & Transform ETL pipeline for tariff data processing."
    )
    parser.add_argument(
        '-c', '--country',
        type=str,
        help='Country code to process (e.g., CA, AU). If not specified, all available countries will be processed.'
    )
    
    args = parser.parse_args()
    
    # Load main configuration to get available countries
    config_path = Path(__file__).resolve().parents[1] / "config" / "main_config.yaml"
    cfg = load_config(config_path)
    available_countries = cfg.get('available_countries', [])
    
    # Determine which countries to process
    if args.country:
        # User specified a specific country
        countries_to_process = [args.country]
        logging.info("Processing specified country: %s", args.country)
    else:
        # No country specified, process all available countries
        countries_to_process = available_countries
        logging.info("No country specified. Processing all available countries: %s", 
                    ", ".join(countries_to_process))
    
    # Run the pipeline for the determined countries
    run_pipeline(countries_to_process)
