"""
Preprocessor for country tariff data files.

This script handles two main preprocessing tasks:
1. Extract tables from HTML files and save as CSV
2. Pivot tariff treatment columns into rows for files without duty/rate/measure columns
"""

import os
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path
import logging
from typing import List, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TariffPreprocessor:
    """Preprocessor for tariff data files."""
    
    def __init__(self, input_base_path: str, output_base_path: str):
        """
        Initialize the preprocessor.
        
        Args:
            input_base_path: Base path for input files
            output_base_path: Base path for output files
        """
        self.input_base_path = Path(input_base_path)
        self.output_base_path = Path(output_base_path)
        
    def process_html_tables(self, html_file_path: str, output_csv_path: Optional[str] = None) -> List[str]:
        """
        Extract all tables from HTML file and combine them into a single CSV.
        For tariff-treatments files, adds tariff_treatment column based on section headings.
        
        Args:
            html_file_path: Path to HTML file
            output_csv_path: Optional output CSV path. If None, creates based on HTML filename
            
        Returns:
            List of created CSV file paths (single file)
        """
        html_path = Path(html_file_path)
        logger.info(f"Processing HTML file: {html_path}")
        
        # Read HTML file
        with open(html_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # Parse HTML
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Find all tables
        tables = soup.find_all('table')
        logger.info(f"Found {len(tables)} tables in {html_path.name}")
        
        if len(tables) == 0:
            logger.warning(f"No tables found in {html_path}")
            return []
        
        # Special handling for EU Trade agreements - only extract "Agreements in place" table
        is_eu_trade_agreements = 'eu trade agreement' in html_path.name.lower()
        if is_eu_trade_agreements:
            logger.info("Detected EU Trade agreements file - extracting only 'Agreements in place' table")
            # Find the h2 heading with "Agreements in place"
            agreements_heading = soup.find('h2', string=lambda text: text and 'Agreements in place' in text)
            if agreements_heading:
                # Find the next table after this heading
                next_table = agreements_heading.find_next('table')
                if next_table:
                    tables = [next_table]
                    logger.info("Found 'Agreements in place' table")
                else:
                    logger.warning("Could not find table after 'Agreements in place' heading")
            else:
                logger.warning("Could not find 'Agreements in place' heading, using first table")
                tables = [tables[0]]
        
        # Create output directory if it doesn't exist
        if output_csv_path:
            output_dir = Path(output_csv_path).parent
            csv_path = Path(output_csv_path)
        else:
            output_dir = self.output_base_path / html_path.parent.name
            output_dir.mkdir(parents=True, exist_ok=True)
            base_name = html_path.stem
            csv_path = output_dir / f"{base_name}.csv"
        
        all_dataframes = []
        
        # Check if this is a tariff-treatments file (has Part1-Part5 sections)
        is_tariff_treatments = 'tariff-treatment' in html_path.name.lower()
        
        # Process each table and collect DataFrames
        for idx, table in enumerate(tables, 1):
            try:
                # Convert table to DataFrame
                df = pd.read_html(str(table))[0]
                
                # Skip empty tables
                if df.empty:
                    logger.warning(f"Skipping empty table {idx} in {html_path.name}")
                    continue
                
                # Rename 'Place' column to 'Country' if it exists
                if 'Place' in df.columns:
                    df.rename(columns={'Place': 'Country'}, inplace=True)
                    logger.info(f"Renamed 'Place' column to 'Country' in table {idx}")
                
                # For tariff-treatments files, add tariff_treatment column
                if is_tariff_treatments:
                    tariff_treatment = self._extract_tariff_treatment(table, soup)
                    logger.info(f"Extracted tariff_treatment for table {idx}: '{tariff_treatment}'")
                    if tariff_treatment:
                        df['tariff_treatment'] = tariff_treatment
                        logger.info(f"Added tariff_treatment: '{tariff_treatment}' to table {idx}")
                else:
                        logger.warning(f"Could not extract tariff_treatment for table {idx}")
                
                all_dataframes.append(df)
                logger.info(f"Processed table {idx}: {len(df)} rows, {len(df.columns)} columns")
                
            except Exception as e:
                logger.error(f"Error processing table {idx} in {html_path}: {e}")
                continue
        
        if not all_dataframes:
            logger.warning(f"No valid tables found in {html_path}")
            return []
        
        # Combine all DataFrames
        if len(all_dataframes) == 1:
            combined_df = all_dataframes[0]
            logger.info(f"Single table extracted with {len(combined_df)} rows")
        else:
            # Concatenate all tables vertically
            combined_df = pd.concat(all_dataframes, ignore_index=True)
            logger.info(f"Combined {len(all_dataframes)} tables into {len(combined_df)} total rows")
        
        # Merge "Country" and "Country or Place" columns if both exist
        if 'Country' in combined_df.columns and 'Country or Place' in combined_df.columns:
            logger.info("Merging 'Country' and 'Country or Place' columns")
            # Fill NaN in Country column with values from "Country or Place"
            combined_df['Country'] = combined_df['Country'].fillna(combined_df['Country or Place'])
            # Drop the "Country or Place" column
            combined_df = combined_df.drop(columns=['Country or Place'])
            logger.info("Merged 'Country or Place' into 'Country' column")
        
        # Check if the extracted data needs pivoting (no duty/rate/measure columns)
        # Skip pivoting for EU Trade agreements file
        columns_lower = [col.lower() for col in combined_df.columns]
        has_duty_rate_measure = any(
            keyword in ' '.join(columns_lower) 
            for keyword in ['duty', 'rate', 'measure']
        )
        
        # Check if tariff_treatment column already exists (from h4/h5 extraction)
        has_tariff_treatment_column = 'tariff_treatment' in combined_df.columns
        
        # Check if table has "country" and "agreement" columns (typical trade agreements format)
        has_country_col = any('country' in col for col in columns_lower)
        has_agreement_col = any('agreement' in col for col in columns_lower)
        is_trade_agreements_table = has_country_col and has_agreement_col
        
        if is_trade_agreements_table:
            logger.info("Detected trade agreements table format (has 'country' and 'agreement' columns) - skipping pivot")
        
        # Don't pivot if: EU Trade agreements, has tariff_treatment, or is a trade agreements table
        if not has_duty_rate_measure and len(combined_df.columns) > 2 and not has_tariff_treatment_column and not is_eu_trade_agreements and not is_trade_agreements_table:
            # This might be a table with tariff treatments as columns
            # Try to detect if we should pivot it
            logger.info("Checking if extracted data needs pivoting...")
            
            # Look for common identifier columns that shouldn't be pivoted
            potential_id_columns = []
            for col in combined_df.columns:
                col_lower = col.lower()
                if any(id_word in col_lower for id_word in ['country', 'name', 'abbreviation', 'code', 'region', 'territory', 'place']):
                    potential_id_columns.append(col)
            
            # If we have identifier columns and other columns, those other columns are likely tariff treatments
            if potential_id_columns and len(potential_id_columns) < len(combined_df.columns):
                treatment_columns = [col for col in combined_df.columns if col not in potential_id_columns]
                
                logger.info(f"Detected pivotable structure with ID columns: {potential_id_columns}")
                logger.info(f"Pivoting treatment columns: {treatment_columns}")
                
                # Pivot the data
                combined_df = combined_df.melt(
                    id_vars=potential_id_columns,
                    value_vars=treatment_columns,
                    var_name='tariff_treatment',
                    value_name='applicable'
                )
                
                # Filter out rows where applicable is empty, null, or indicates "no"
                # Handle various representations of "no" including invisible text
                combined_df = combined_df[combined_df['applicable'].notna()]
                combined_df = combined_df[combined_df['applicable'] != '']
                combined_df = combined_df[~combined_df['applicable'].astype(str).str.lower().str.contains('wb-inv|no', na=False, regex=True)]
                
                # Handle "Other" column specially - the value itself is the tariff treatment name
                # For rows where tariff_treatment is "Other" and applicable contains treatment codes
                other_mask = combined_df['tariff_treatment'].str.lower() == 'other'
                if other_mask.any():
                    # For "Other" rows, check if applicable contains treatment codes (not just "yes")
                    other_rows = combined_df[other_mask].copy()
                    
                    # Split comma-separated values in "Other" column (e.g., "AUT, CPTPT" -> multiple rows)
                    expanded_rows = []
                    for idx, row in other_rows.iterrows():
                        applicable_val = str(row['applicable']).strip()
                        if applicable_val.lower() not in ['yes', 'no', '']:
                            # Split by comma and create a row for each treatment
                            treatments = [t.strip() for t in applicable_val.split(',')]
                            for treatment in treatments:
                                if treatment:
                                    new_row = row.copy()
                                    new_row['tariff_treatment'] = treatment
                                    new_row['applicable'] = 'yes'
                                    expanded_rows.append(new_row)
                    
                    # Remove the original "Other" rows and add the expanded rows
                    combined_df = combined_df[~other_mask]
                    if expanded_rows:
                        expanded_df = pd.DataFrame(expanded_rows)
                        combined_df = pd.concat([combined_df, expanded_df], ignore_index=True)
                        logger.info(f"Expanded 'Other' column into {len(expanded_rows)} treatment rows")
                
                # Standardize "applicable" to "yes" for all remaining rows
                combined_df['applicable'] = 'yes'
                
                logger.info(f"After pivoting and filtering: {len(combined_df)} rows")
        
        # Clean up the dataframe
        # Remove columns that are completely empty or have only one unique value that's empty/null
        columns_to_drop = []
        for col in combined_df.columns:
            if combined_df[col].isna().all() or (combined_df[col].nunique() <= 1 and combined_df[col].dropna().empty):
                columns_to_drop.append(col)
                logger.info(f"Dropping empty column: {col}")
        
        if columns_to_drop:
            combined_df = combined_df.drop(columns=columns_to_drop)
        
        # If tariff_treatment column exists, validate it has proper values
        if 'tariff_treatment' in combined_df.columns:
            # Check if values look like they came from h4/h5 headings (should have "Part" or "Division")
            sample_values = combined_df['tariff_treatment'].dropna().unique()
            if len(sample_values) > 0:
                # If all values are just "tariff_treatment" or similar placeholders, it's invalid
                is_valid = any('Part' in str(val) or 'Division' in str(val) or 'Countries' in str(val) 
                              for val in sample_values[:5])  # Check first 5 unique values
                
                if not is_valid:
                    logger.warning(f"tariff_treatment column appears to have invalid values: {list(sample_values[:3])}")
                    logger.warning("This might be a column header from the table, not extracted h4/h5 values")
            
            # Remove rows where tariff_treatment is literally "tariff_treatment" or similar placeholder
            mask = combined_df['tariff_treatment'].astype(str).str.lower().str.contains('^tariff', na=False, regex=True)
            if mask.any():
                logger.warning(f"Found {mask.sum()} rows with placeholder tariff_treatment values, removing them")
                combined_df = combined_df[~mask]
        
        # Log final status
        if is_eu_trade_agreements:
            logger.info("EU Trade agreements processed - no pivoting applied (data is already in correct format)")
        elif is_trade_agreements_table:
            logger.info("Trade agreements table processed - no pivoting applied (has 'country' and 'agreement' columns)")
        
        # Save to CSV
        combined_df.to_csv(csv_path, index=False, encoding='utf-8')
        logger.info(f"Saved combined data to {csv_path}")
        
        return [str(csv_path)]
    
    def _extract_tariff_treatment(self, table, soup) -> Optional[str]:
        """
        Extract the tariff treatment heading for a table from tariff-treatments HTML.
        Looks for the closest h4 (Part heading) or h5 (Division heading) before the table.
        
        Args:
            table: BeautifulSoup table element
            soup: Full BeautifulSoup object
            
        Returns:
            Tariff treatment text or None
        """
        try:
            # Find the parent div with an id (Part1, Part2, etc.)
            parent_div = table.find_parent('div', id=True)
            
            if parent_div:
                # First, check if there's an h5 (Division) heading before this table
                # Navigate backwards from table to find the closest h5
                current = table
                h5_found = None
                while current:
                    current = current.find_previous_sibling()
                    if current is None:
                        break
                    if current.name == 'h5':
                        h5_found = current
                        break
                    # Stop if we hit another table or h4
                    if current.name in ['table', 'h4']:
                        break
                
                # If h5 found, use it (Division level)
                if h5_found:
                    return h5_found.get_text(strip=True)
                
                # Otherwise, use h4 (Part level)
                h4 = parent_div.find('h4')
                if h4:
                    return h4.get_text(strip=True)
            
            return None
            
        except Exception as e:
            logger.warning(f"Could not extract tariff treatment for table: {e}")
            return None
    
    def pivot_tariff_treatments(
        self, 
        csv_file_path: str, 
        output_csv_path: Optional[str] = None,
        id_columns: Optional[List[str]] = None,
        exclude_columns: Optional[List[str]] = None
    ) -> str:
        """
        Pivot tariff treatment columns into rows.
        
        This is for files where tariff treatments (like MFN, LDCT, UST, etc.) are in columns,
        and we want to pivot them into rows with 'tariff_treatment' and 'rate' columns.
        
        Args:
            csv_file_path: Path to CSV file
            output_csv_path: Optional output CSV path
            id_columns: List of columns to keep as identifiers (not to pivot)
            exclude_columns: List of columns to exclude entirely
            
        Returns:
            Path to created CSV file
        """
        csv_path = Path(csv_file_path)
        logger.info(f"Processing CSV file for pivoting: {csv_path}")
        
        # Read CSV
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} rows from {csv_path.name}")
        
        # Determine which columns to pivot
        if id_columns is None:
            # Default columns to keep as identifiers for Canada TPHS.csv
            id_columns = [
                'TARIFF', 'EFF_DATE', 'CHANGE', 'SUB_CHAP', 
                'DESC1', 'DESC2', 'DESC3', 'FOOTNOTE', 'UOM', 'row_id'
            ]
            # Keep only columns that exist in the dataframe
            id_columns = [col for col in id_columns if col in df.columns]
        
        if exclude_columns is None:
            exclude_columns = []
        
        # Identify tariff treatment columns (columns to pivot)
        treatment_columns = [
            col for col in df.columns 
            if col not in id_columns and col not in exclude_columns
        ]
        
        logger.info(f"Pivoting {len(treatment_columns)} tariff treatment columns: {treatment_columns}")
        
        # Melt the dataframe to pivot tariff treatments
        df_melted = df.melt(
            id_vars=id_columns,
            value_vars=treatment_columns,
            var_name='tariff_treatment',
            value_name='rate'
        )
        
        # Remove rows where rate is null or empty
        df_melted = df_melted.dropna(subset=['rate'])
        df_melted = df_melted[df_melted['rate'] != '']
        
        logger.info(f"After pivoting: {len(df_melted)} rows")
        
        # Determine output path
        if output_csv_path:
            output_path = Path(output_csv_path)
        else:
            output_dir = self.output_base_path / csv_path.parent.name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{csv_path.stem}_pivoted.csv"
        
        # Save to CSV
        df_melted.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"Saved pivoted data to {output_path}")
        
        return str(output_path)
    
    def detect_and_process_file(self, file_path: str) -> List[str]:
        """
        Automatically detect file type and apply appropriate preprocessing.
        
        Args:
            file_path: Path to file to process
            
        Returns:
            List of created output files
        """
        file_path = Path(file_path)
        
        if file_path.suffix.lower() in ['.html', '.htm', '.mhtml']:
            return self.process_html_tables(str(file_path))
        elif file_path.suffix.lower() == '.csv':
            # Check if it needs pivoting (looking for duty/rate/measure columns)
            df = pd.read_csv(file_path, nrows=0)  # Just read headers
            columns_lower = [col.lower() for col in df.columns]
            
            has_duty_rate_measure = any(
                keyword in ' '.join(columns_lower) 
                for keyword in ['duty', 'rate', 'measure']
            )
            
            if not has_duty_rate_measure:
                logger.info(f"{file_path.name} appears to need pivoting (no duty/rate/measure columns)")
                return [self.pivot_tariff_treatments(str(file_path))]
            else:
                logger.info(f"{file_path.name} appears to have duty/rate/measure columns, skipping")
                return []
        else:
            logger.warning(f"Unsupported file type: {file_path.suffix}")
            return []
    
    def process_country_directory(self, country_code: str) -> dict:
        """
        Process all files in a country's input directory.
        
        Args:
            country_code: Country code (e.g., 'CA', 'AU', 'US')
            
        Returns:
            Dictionary with processing results
        """
        country_input_dir = self.input_base_path / country_code
        
        if not country_input_dir.exists():
            logger.error(f"Country directory not found: {country_input_dir}")
            return {'error': f"Directory not found: {country_input_dir}"}
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing country: {country_code}")
        logger.info(f"{'='*60}")
        
        results = {
            'country': country_code,
            'processed_files': [],
            'output_files': [],
            'errors': []
        }
        
        # Process each file in the directory
        for file_path in country_input_dir.iterdir():
            if file_path.is_file() and not file_path.name.startswith('.'):
                try:
                    logger.info(f"\nProcessing: {file_path.name}")
                    output_files = self.detect_and_process_file(str(file_path))
                    
                    results['processed_files'].append(str(file_path))
                    results['output_files'].extend(output_files)
                    
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
                    results['errors'].append({
                        'file': str(file_path),
                        'error': str(e)
                    })
        
        return results
    
    def process_all_countries(self) -> dict:
        """
        Process all country directories in the input base path.
        
        Returns:
            Dictionary with processing results for all countries
        """
        all_results = {}
        
        # Find all country directories
        if not self.input_base_path.exists():
            logger.error(f"Input base path not found: {self.input_base_path}")
            return {'error': f"Input base path not found: {self.input_base_path}"}
        
        for country_dir in self.input_base_path.iterdir():
            if country_dir.is_dir() and not country_dir.name.startswith('.'):
                country_code = country_dir.name
                results = self.process_country_directory(country_code)
                all_results[country_code] = results
        
        return all_results


def main():
    """Main entry point for the preprocessor."""
    import argparse
    import sys
    
    # Get project root directory (preprocessor.py is in project_root/src/)
    # __file__ is project_root/src/preprocessor.py
    # parents[0] = src/, parents[1] = project_root/
    project_root = Path(__file__).resolve().parents[1]
    
    # Set up command-line argument parsing
    parser = argparse.ArgumentParser(
        description="Preprocess tariff data files: extract HTML tables and pivot tariff treatments."
    )
    parser.add_argument(
        '-c', '--country',
        type=str,
        help='Country code to process (e.g., CA, AU). If not specified, all available countries will be processed.'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        default=None,
        help='Base input directory path (default: project_root/data/input)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Base output directory path (default: project_root/data/preprocessed)'
    )
    
    args = parser.parse_args()
    
    # Define paths from arguments or use defaults
    if args.input_dir:
        input_base = Path(args.input_dir)
    else:
        input_base = project_root / "data" / "input"
    
    if args.output_dir:
        output_base = Path(args.output_dir)
    else:
        output_base = project_root / "data" / "preprocessed"
    
    # Make paths absolute if they aren't already
    if not input_base.is_absolute():
        input_base = project_root / input_base
    if not output_base.is_absolute():
        output_base = project_root / output_base
    
    logger.info(f"Input directory: {input_base}")
    logger.info(f"Output directory: {output_base}")
    
    # Create preprocessor
    preprocessor = TariffPreprocessor(str(input_base), str(output_base))
    
    # Process based on arguments
    if args.country:
        # Process specific country
        logger.info(f"Processing specified country: {args.country}")
        results = {args.country: preprocessor.process_country_directory(args.country)}
    else:
    # Process all countries
        logger.info("No country specified. Processing all available countries...")
        results = preprocessor.process_all_countries()
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("PREPROCESSING SUMMARY")
    logger.info("="*60)
    
    for country, data in results.items():
        if 'error' in data:
            logger.error(f"{country}: {data['error']}")
            continue
            
        logger.info(f"\n{country}:")
        logger.info(f"  Processed files: {len(data['processed_files'])}")
        logger.info(f"  Output files: {len(data['output_files'])}")
        if data['errors']:
            logger.warning(f"  Errors: {len(data['errors'])}")
            for error in data['errors']:
                logger.warning(f"    - {error['file']}: {error['error']}")
    
    logger.info("\nPreprocessing complete!")


if __name__ == "__main__":
    main()

