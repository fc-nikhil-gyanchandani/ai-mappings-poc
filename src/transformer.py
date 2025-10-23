"""
Transformer module for converting canonical (raw) data to staging (cleaned) data.

This module handles:
1. Parsing duty rates from raw text into structured fields
2. Normalizing codes and identifiers
3. Extracting distinct HS codes
4. Mapping country names to ISO codes
"""

import pandas as pd
import logging
import re
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timezone
import argparse
import sys
import json

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class Transformer:
    """
    Transformer class for converting canonical data to staging format.
    
    Handles transformations from raw extracted data to cleaned, normalized staging data:
    - canonical_duty_rates -> staging_duty_rates (parse duty rates, normalize codes)
    - canonical_duty_rates -> staging_hs_codes (extract distinct HS codes)
    - canonical_country_origin_groups -> staging_country_origin_groups (map country names to ISO codes)
    """
    
    def __init__(self, transformations_dir: Path = None):
        """
        Initialize the Transformer.
        
        Args:
            transformations_dir: Path to transformations config directory
        """
        self.logger = logging.getLogger(__name__)
        
        # Set transformations directory
        if transformations_dir is None:
            # Default to project_root/config/transformations
            # __file__ is in project_root/src/transformer.py
            # parents[0] = src/, parents[1] = project_root/
            project_root = Path(__file__).resolve().parents[1]
            transformations_dir = project_root / "config" / "transformations"
        self.transformations_dir = transformations_dir
        
        # Cache for loaded transformation configs
        self.transformation_configs = {}
        
        # Currency mapping for common currency symbols
        self.currency_map = {
            '$': 'USD',
            'C$': 'CAD',
            'A$': 'AUD',
            '€': 'EUR',
            '£': 'GBP',
            '¥': 'JPY',
            'c': 'USD',  # cents
            '¢': 'USD',  # cent symbol
        }
        self.country_defaults = {
            'AU': {'currency_code': 'AUD', 'treatment_code': 'MFN', 'origin_group_code': 'GENERAL'},
            'CA': {'currency_code': 'CAD', 'treatment_code': 'MFN', 'origin_group_code': 'GENERAL'},
            'EU': {'currency_code': 'EUR', 'treatment_code': 'ERGA OMNES', 'origin_group_code': 'GENERAL'},
            'UK': {'currency_code': 'GBP', 'treatment_code': 'MFN', 'origin_group_code': 'GENERAL'},
            'US': {'currency_code': 'USD', 'treatment_code': 'HTS', 'origin_group_code': 'GENERAL'},
        }
        self.load_transformation_config()
    
    def load_transformation_config(self) -> None:
        """
        Load transformation configuration for a specific country.
        
        Args:
            country_code: Country code (e.g., 'CA', 'US')
            
        Returns:
            Dictionary with transformation configuration
        """
        
        config_path = self.transformations_dir / "transformations.yaml"
        
        if not config_path.exists():
            self.logger.warning(f"Transformation config not found for at {config_path}")
            return {}
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
            self.transformation_configs = config
            self.logger.info(f"Loaded transformation config")
            return config
        except Exception as e:
            self.logger.error(f"Failed to load transformation config: {e}")
            return {}
    
    def transform_duty_rates(self, df: pd.DataFrame, country_code: str = None) -> pd.DataFrame:
        """
        Transform canonical_duty_rates to staging_duty_rates format.
        
        Transformations:
        - Parse duty_rate_raw_text to extract ad_valorem_percent, specific_min, specific_max
        - Extract currency_code from duty rate or use country default
        - Normalize hs_code (strip dots, normalize format)
        - Normalize treatment codes to uppercase
        - Extract origin_group_code from origin_description_raw or tariff_treatment_code
        
        Args:
            df: DataFrame with canonical_duty_rates schema
            country_code: Optional country code to load transformation config
            
        Returns:
            DataFrame with staging_duty_rates schema
        """
        self.logger.info(f"Transforming {len(df)} canonical duty rate records to staging format")
        
        if df.empty:
            return self._create_empty_staging_duty_rates()
        
        # Load transformation config if country_code provided
        transform_config = self.transformation_configs
        
        # Get defaults from config or use fallback
        country_defaults = self.country_defaults.get(country_code, {})
        
        # Create a copy to avoid modifying original
        result_df = df.copy()
        
        # Add destination_country_iso if it's not present
        if 'destination_country_iso' not in result_df.columns and country_code:
            result_df['destination_country_iso'] = country_code.upper()
        
        # Parse duty rate raw text
        parsed_rates = result_df['duty_rate_raw_text'].apply(self._parse_duty_rate)
        result_df['ad_valorem_percent'] = parsed_rates.apply(lambda x: x['ad_valorem'])
        result_df['specific_min'] = parsed_rates.apply(lambda x: x['specific_min'])
        result_df['specific_max'] = parsed_rates.apply(lambda x: x['specific_max'])
        result_df['currency_code'] = parsed_rates.apply(lambda x: x['currency'])
        
        # If currency not found in duty rate, use default from config
        default_currency = country_defaults.get('currency_code', 'USD')
        result_df['currency_code'] = result_df.apply(
            lambda row: row['currency_code'] if pd.notna(row['currency_code']) 
            else default_currency,
            axis=1
        )
        
        # Normalize HS code - remove dots, dashes, spaces
        result_df['hs_code'] = result_df['hs_code'].apply(self._normalize_hs_code)
        
        # Extract origin_group_code from tariff_treatment_code or origin_description_raw
        default_origin_group = country_defaults.get('origin_group_code', 'GENERAL')
        result_df['origin_group_code'] = result_df.apply(
            lambda row: self._extract_origin_group_code(
                row.get('tariff_treatment_code'),
                row.get('origin_description_raw'),
                default_origin_group
            ),
            axis=1
        )
        
        # Extract treatment_code from tariff_treatment_code or measure_type_raw
        default_treatment = country_defaults.get('treatment_code', 'MFN')
        result_df['treatment_code'] = result_df.apply(
            lambda row: self._extract_treatment_code(
                row.get('tariff_treatment_code'),
                row.get('measure_type_raw'),
                default_treatment
            ),
            axis=1
        )
        
        # Normalize unit of measure
        if 'unit_of_measure' in result_df.columns:
            result_df['unit_of_measure'] = result_df['unit_of_measure'].apply(
                self._normalize_unit_of_measure
            )
        
        # Select and reorder columns for staging schema
        staging_columns = [
            'destination_country_iso',
            'origin_group_code',
            'hs_code',
            'treatment_code',
            'ad_valorem_percent',
            'specific_min',
            'specific_max',
            'currency_code',
            'unit_of_measure'
        ]
        
        # Keep only staging columns that exist
        available_columns = [col for col in staging_columns if col in result_df.columns]
        result_df = result_df[available_columns]
        
        # Drop rows where required fields are null
        required_fields = ['destination_country_iso', 'origin_group_code', 'hs_code', 'treatment_code']
        result_df = result_df.dropna(subset=required_fields)
        
        # Drop duplicates based on primary key
        result_df = result_df.drop_duplicates(
            subset=['destination_country_iso', 'origin_group_code', 'hs_code', 'treatment_code'],
            keep='first'
        )
        
        self.logger.info(f"Transformed to {len(result_df)} staging duty rate records")
        return result_df
    
    def transform_hs_codes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform canonical_duty_rates to staging_hs_codes format.
        
        Extracts distinct HS codes with their descriptions.
        
        Args:
            df: DataFrame with canonical_duty_rates schema
            
        Returns:
            DataFrame with staging_hs_codes schema
        """
        self.logger.info(f"Extracting HS codes from {len(df)} canonical records")
        
        if df.empty:
            return pd.DataFrame(columns=['hs_code', 'description'])
        
        # Create a copy
        result_df = df.copy()
        
        # Normalize HS code
        result_df['hs_code'] = result_df['hs_code'].apply(self._normalize_hs_code)
        
        # Select hs_code and description
        result_df = result_df[['hs_code', 'hs_code_description']].copy()
        result_df.rename(columns={'hs_code_description': 'description'}, inplace=True)
        
        # Drop rows where hs_code is null
        result_df = result_df.dropna(subset=['hs_code'])
        
        # For each HS code, keep the first non-null description
        # Group by hs_code and take first non-null description
        result_df['description'] = result_df['description'].fillna('')
        result_df = result_df.groupby('hs_code', as_index=False).agg({
            'description': lambda x: next((d for d in x if d), '')
        })
        
        # Ensure description is not null (replace empty with placeholder)
        result_df['description'] = result_df['description'].replace('', 'No description available')
        
        self.logger.info(f"Extracted {len(result_df)} distinct HS codes")
        return result_df
    
    def transform_country_origin_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform canonical_country_origin_groups to staging_country_origin_groups format.
        
        Transformations:
        - Map member_country_name_raw to country_iso (ISO2 code)
        - Extract and normalize origin_group_code from origin_group_code_raw or origin_group_name_raw
        
        Args:
            df: DataFrame with canonical_country_origin_groups schema
            
        Returns:
            DataFrame with staging_country_origin_groups schema
        """
        self.logger.info(f"Transforming {len(df)} canonical country-origin-group records to staging format")
        
        if df.empty:
            return pd.DataFrame(columns=['country_iso', 'origin_group_code'])
        
        # Create a copy
        result_df = df.copy()
        
        # Map country name to ISO2 code
        result_df['country_iso'] = result_df['member_country_name_raw'].apply(
            self._map_country_name_to_iso2
        )
        
        # If member_country_code_raw exists and looks like ISO2, use it
        if 'member_country_code_raw' in result_df.columns:
            result_df['country_iso'] = result_df.apply(
                lambda row: row['member_country_code_raw'].upper() 
                if pd.notna(row['member_country_code_raw']) and len(str(row['member_country_code_raw']).strip()) == 2
                else row['country_iso'],
                axis=1
            )
        
        # Extract origin_group_code from origin_group_code_raw or origin_group_name_raw
        result_df['origin_group_code'] = result_df.apply(
            lambda row: self._extract_origin_group_code(
                row.get('origin_group_code_raw'),
                row.get('origin_group_name_raw')
            ),
            axis=1
        )
        
        # Select staging columns
        result_df = result_df[['country_iso', 'origin_group_code']].copy()
        
        # Drop rows where required fields are null
        result_df = result_df.dropna(subset=['country_iso', 'origin_group_code'])
        
        # Drop duplicates
        result_df = result_df.drop_duplicates(subset=['country_iso', 'origin_group_code'], keep='first')
        
        self.logger.info(f"Transformed to {len(result_df)} staging country-origin-group records")
        return result_df
    
    def _parse_duty_rate(self, duty_rate_text: str) -> Dict[str, Optional[float]]:
        """
        Parse duty rate raw text to extract components.
        
        Handles formats like:
        - "5%" -> ad_valorem: 5.0
        - "Free" -> ad_valorem: 0.0
        - "1.2c/kg" -> specific_min: 1.2, currency: USD, unit: kg
        - "10% or $5/kg" -> ad_valorem: 10.0, specific_min: 5.0
        - "5%-10%" -> ad_valorem: 5.0 (takes minimum)
        
        Args:
            duty_rate_text: Raw duty rate string
            
        Returns:
            Dictionary with ad_valorem, specific_min, specific_max, currency
        """
        result = {
            'ad_valorem': None,
            'specific_min': None,
            'specific_max': None,
            'currency': None
        }
        
        if pd.isna(duty_rate_text) or not duty_rate_text:
            return result
        
        text = str(duty_rate_text).strip()
        
        # Handle "Free" or "0"
        if text.upper() in ['FREE', 'NIL', 'EXEMPT']:
            result['ad_valorem'] = 0.0
            return result
        
        # Extract percentage (ad valorem)
        percent_match = re.search(r'(\d+\.?\d*)\s*%', text)
        if percent_match:
            result['ad_valorem'] = float(percent_match.group(1))
        
        # Extract specific duty with currency
        # Look for patterns like: 1.2c/kg, $5/unit, 0.5¢/kg, €10/L
        specific_pattern = r'([C$A€£¥¢c]?)\s*(\d+\.?\d*)\s*([C$A€£¥¢c]?)\s*/\s*(\w+)'
        specific_matches = re.finditer(specific_pattern, text, re.IGNORECASE)
        
        for match in specific_matches:
            prefix, amount, suffix, unit = match.groups()
            amount = float(amount)
            
            # Determine currency from prefix or suffix
            currency_symbol = prefix if prefix else suffix
            if currency_symbol in self.currency_map:
                result['currency'] = self.currency_map[currency_symbol]
            
            # Convert cents to dollars if needed
            if currency_symbol.lower() in ['c', '¢']:
                amount = amount / 100
            
            if result['specific_min'] is None:
                result['specific_min'] = amount
            else:
                result['specific_max'] = amount
        
        return result
    
    def _normalize_hs_code(self, hs_code: str) -> Optional[str]:
        """
        Normalize HS code by removing dots, dashes, spaces.
        
        Args:
            hs_code: Raw HS code string
            
        Returns:
            Normalized HS code (digits only) or None
        """
        if pd.isna(hs_code) or not hs_code:
            return None
        
        # Remove all non-digit characters
        normalized = re.sub(r'[^\d]', '', str(hs_code))
        
        # Ensure it's 6-10 digits
        if len(normalized) >= 6 and len(normalized) <= 10:
            # Strip leading zeros, but keep at least 6 digits
            normalized = normalized.lstrip('0')
            if len(normalized) < 6:
                # Need to keep some leading zeros
                return str(hs_code).replace('.', '').replace('-', '').replace(' ', '')[:10]
            return normalized
        
        return None
    
    def _extract_origin_group_code(self, code_field: str, name_field: str, default: str = 'GENERAL') -> str:
        """
        Extract and normalize origin group code.
        
        Args:
            code_field: Raw code field (tariff_treatment_code or origin_group_code_raw)
            name_field: Raw name/description field
            default: Default value if extraction fails
            
        Returns:
            Normalized origin group code or default value
        """
        # Priority 1: Use code field if available
        if pd.notna(code_field) and code_field:
            code = str(code_field).strip().upper()
            # Remove special characters except spaces and hyphens
            code = re.sub(r'[^\w\s\-]', '', code)
            return code
        
        # Priority 2: Extract from name field
        if pd.notna(name_field) and name_field:
            name = str(name_field).strip()
            # Try to extract common codes from names
            # Look for patterns like MFN, CPTPP, GPT, etc.
            code_match = re.search(r'\b([A-Z]{2,}(?:\-[A-Z]+)?)\b', name)
            if code_match:
                return code_match.group(1)
            # If no code found, use first significant word as code
            words = name.split()
            if words:
                return words[0].upper()
        
        # Priority 3: Use default from config
        return default
    
    def _extract_treatment_code(self, tariff_code: str, measure_type: str, default: str = 'MFN') -> str:
        """
        Extract treatment code from tariff_treatment_code or measure_type_raw.
        
        Args:
            tariff_code: tariff_treatment_code value
            measure_type: measure_type_raw value
            default: Default value if extraction fails
            
        Returns:
            Normalized treatment code or default value
        """
        # Priority 1: Use tariff_treatment_code if available
        if pd.notna(tariff_code) and tariff_code:
            return str(tariff_code).strip().upper()
        
        # Priority 2: Extract from measure_type
        if pd.notna(measure_type) and measure_type:
            # Try to extract code patterns
            code_match = re.search(r'\b([A-Z]{2,})\b', str(measure_type))
            if code_match:
                return code_match.group(1)
            return str(measure_type).strip().upper()[:20]  # Truncate long descriptions
        
        # Priority 3: Use default from config
        return default
    
    def _normalize_unit_of_measure(self, unit: str) -> Optional[str]:
        """
        Normalize unit of measure.
        
        Args:
            unit: Raw unit string
            
        Returns:
            Normalized unit or None
        """
        if pd.isna(unit) or not unit:
            return None
        
        unit = str(unit).strip().lower()
        
        # Common unit mappings
        unit_map = {
            'no': 'unit',
            'number': 'unit',
            'pcs': 'unit',
            'piece': 'unit',
            'par': 'pair',
            'pairs': 'pair',
            'kg': 'kg',
            'kilogram': 'kg',
            'l': 'L',
            'liter': 'L',
            'litre': 'L',
            't': 'tonne',
            'ton': 'tonne',
            'tonne': 'tonne',
        }
        
        return unit_map.get(unit, unit)
    
    def _map_country_name_to_iso2(self, country_name: str) -> Optional[str]:
        """
        Map country name to ISO 3166-1 alpha-2 code.
        
        Note: This is a basic implementation. For production, use a comprehensive
        country mapping library like pycountry.
        
        Args:
            country_name: Full country name
            
        Returns:
            ISO2 code or None
        """
        if pd.isna(country_name) or not country_name:
            return None
        
        name = str(country_name).strip().lower()
        
        # Common country mappings (extend this as needed)
        country_map = {
            'united states': 'US',
            'canada': 'CA',
            'mexico': 'MX',
            'united kingdom': 'GB',
            'australia': 'AU',
            'new zealand': 'NZ',
            'japan': 'JP',
            'china': 'CN',
            'india': 'IN',
            'germany': 'DE',
            'france': 'FR',
            'italy': 'IT',
            'spain': 'ES',
            'south korea': 'KR',
            'korea': 'KR',
            'brazil': 'BR',
            'argentina': 'AR',
            'chile': 'CL',
            'peru': 'PE',
            'colombia': 'CO',
            'singapore': 'SG',
            'vietnam': 'VN',
            'thailand': 'TH',
            'malaysia': 'MY',
            'indonesia': 'ID',
            'philippines': 'PH',
            'afghanistan': 'AF',
            'albania': 'AL',
            'algeria': 'DZ',
            'american samoa': 'AS',
            'anguilla': 'AI',
            'aruba': 'AW',
            'antigua and barbuda': 'AG',
        }
        
        return country_map.get(name, None)
    
    def _create_empty_staging_duty_rates(self) -> pd.DataFrame:
        """Create an empty DataFrame with staging_duty_rates schema."""
        return pd.DataFrame(columns=[
            'destination_country_iso',
            'origin_group_code',
            'hs_code',
            'treatment_code',
            'ad_valorem_percent',
            'specific_min',
            'specific_max',
            'currency_code',
            'unit_of_measure'
        ])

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

def run_standalone_transformation(country_code: str, project_root: Path):
    """
    Runs only the transformation stage for a specific country.
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("Starting STANDALONE TRANSFORMATION for country: %s", country_code)
    logger.info("=" * 80)

    # 1. Load Main Configuration
    config_path = project_root / "config" / "main_config.yaml"
    cfg = load_config(config_path)

    # 2. Get Directory Paths
    base_output_dir = project_root / cfg.get("paths", {}).get("output_data_dir", "data/output/")
    mappings_dir = project_root / cfg.get("paths", {}).get("mappings_dir", "config/mappings/")

    # 3. Construct Country-Specific Paths
    country_canonical_dir = base_output_dir / country_code / "canonical"
    country_staging_dir = base_output_dir / country_code / "staging"
    
    country_mapping_path = mappings_dir / country_code / "mappings.json"
    if not country_mapping_path.exists():
        country_mapping_path = mappings_dir / country_code / "mappings.yaml"

    # 4. Ensure Staging Directory Exists
    country_staging_dir.mkdir(parents=True, exist_ok=True)

    # 5. Load Country Mapping to know which tables to process
    if not country_mapping_path.exists():
        logger.error(f"Mapping file not found for {country_code} at {country_mapping_path.parent}")
        return
    
    country_mappings = load_config(country_mapping_path)
    transformer = Transformer()

    # 6. Iterate through canonical files defined in mappings
    for source_file, value in country_mappings.items():
        if not isinstance(value, dict) or not value:
            continue

        # The canonical table is the key of the inner dictionary
        canonical_table = list(value.keys())[0]
        mapping_config = value[canonical_table]

        canonical_filename = Path(source_file).stem + '.parquet'
        canonical_input_path = country_canonical_dir / canonical_filename
        
        if not canonical_input_path.exists():
            logger.error(f"Canonical input file not found, please run extractor first: {canonical_input_path}")
            continue
        
        logger.info(f"Loading canonical data from: {canonical_input_path}")
        canonical_df = pd.read_parquet(canonical_input_path)
        
        # 7. Transform based on canonical table type
        logger.info(f"Transforming table type: {canonical_table}")
        try:
            if canonical_table == 'canonical_duty_rates':
                staging_duty_rates_df = transformer.transform_duty_rates(canonical_df, country_code=country_code)
                staging_duty_rates_path = country_staging_dir / "staging_duty_rates.parquet"
                staging_duty_rates_df.to_parquet(staging_duty_rates_path, index=False)
                logger.info(f"Successfully wrote {len(staging_duty_rates_df)} staging duty rate rows to {staging_duty_rates_path}")

                staging_hs_codes_df = transformer.transform_hs_codes(canonical_df)
                staging_hs_codes_path = country_staging_dir / "staging_hs_codes.parquet"
                staging_hs_codes_df.to_parquet(staging_hs_codes_path, index=False)
                logger.info(f"Successfully wrote {len(staging_hs_codes_df)} staging HS code rows to {staging_hs_codes_path}")

            elif canonical_table == 'canonical_country_origin_groups':
                staging_groups_df = transformer.transform_country_origin_groups(canonical_df)
                staging_groups_path = country_staging_dir / "staging_country_origin_groups.parquet"
                staging_groups_df.to_parquet(staging_groups_path, index=False)
                logger.info(f"Successfully wrote {len(staging_groups_df)} staging country-origin-group rows to {staging_groups_path}")
            else:
                logger.warning(f"Unknown canonical table type: {canonical_table}. Skipping transformation.")

        except Exception as e:
            logger.error(f"Failed to transform {source_file}: {e}", exc_info=True)
            continue

    logger.info("=" * 80)
    logger.info("Standalone transformation finished for country: %s", country_code)
    logger.info("=" * 80)

if __name__ == "__main__":
    project_root_path = Path(__file__).resolve().parent.parent
    if str(project_root_path) not in sys.path:
        sys.path.insert(0, str(project_root_path))
        
    setup_logging()
    
    parser = argparse.ArgumentParser(description="Run only the TRANSFORM stage of the ETL pipeline.")
    parser.add_argument(
        '-c', '--country',
        type=str,
        required=True,
        help='Country code to process (e.g., CA, AU).'
    )
    
    args = parser.parse_args()
    
    run_standalone_transformation(args.country, project_root_path)

