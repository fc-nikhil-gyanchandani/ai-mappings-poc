"""
Main module combining CSV/Excel reading, YAML loading, and header mapping
"""

import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, List, Union
from .mapper import HeaderMapper


class DataMappingPipeline:
    """
    Complete pipeline for reading data files and mapping headers to YAML schema
    """
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1):
        """
        Initialize the pipeline with a HeaderMapper
        
        Args:
            model: OpenAI model to use
            temperature: Temperature for LLM responses
        """
        self.mapper = HeaderMapper(model=model, temperature=temperature)
        self.df = None
        self.yaml_content = None
        self.mapping = None
    
    def read_data(self, file_path: str, **kwargs) -> pd.DataFrame:
        """
        Read CSV or Excel file into a pandas DataFrame
        
        Args:
            file_path: Path to the CSV or Excel file
            **kwargs: Additional arguments to pass to pandas read functions
        
        Returns:
            Loaded DataFrame
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Determine file type and read accordingly
        if file_path.suffix.lower() == '.csv':
            self.df = pd.read_csv(file_path, **kwargs)
        elif file_path.suffix.lower() in ['.xlsx', '.xls', '.xlsm']:
            self.df = pd.read_excel(file_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}. Supported: .csv, .xlsx, .xls, .xlsm")
        
        print(f"✓ Successfully loaded {len(self.df)} rows from {file_path.name}")
        return self.df
    
    def read_yaml(self, yaml_path: str) -> str:
        """
        Read YAML file and convert to complete string maintaining all content
        
        Args:
            yaml_path: Path to the YAML file
        
        Returns:
            Complete YAML content as string
        """
        yaml_path = Path(yaml_path)
        
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML file not found: {yaml_path}")
        
        # Read the entire file as string to maintain original formatting
        with open(yaml_path, 'r', encoding='utf-8') as f:
            self.yaml_content = f.read()
        
        # Validate it's proper YAML by attempting to parse
        try:
            yaml.safe_load(self.yaml_content)
            print(f"✓ Successfully loaded YAML from {yaml_path.name}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML file: {e}")
        
        return self.yaml_content
    
    def get_sample_data(self, num_samples: int = 5) -> Dict[str, List]:
        """
        Extract sample data from the dataframe for each column
        
        Args:
            num_samples: Number of sample values to extract per column
        
        Returns:
            Dictionary with column names as keys and sample values as lists
        """
        if self.df is None:
            raise ValueError("No data loaded. Call read_data() first.")
        
        sample_data = {}
        for column in self.df.columns:
            # Get non-null sample values
            samples = self.df[column].dropna().head(num_samples).tolist()
            sample_data[column] = samples
        
        return sample_data
    
    def perform_mapping(self, num_samples: int = 5) -> Dict[str, Union[str, None]]:
        """
        Perform the header mapping using LLM
        
        Args:
            num_samples: Number of sample values to use for context
        
        Returns:
            Mapping dictionary
        """
        if self.df is None:
            raise ValueError("No data loaded. Call read_data() first.")
        
        if self.yaml_content is None:
            raise ValueError("No YAML loaded. Call read_yaml() first.")
        
        print("\n🔄 Analyzing headers and generating mapping...")
        
        # Get headers and sample data
        headers = self.df.columns.tolist()
        sample_data = self.get_sample_data(num_samples)
        
        # Perform mapping
        self.mapping = self.mapper.map_headers(headers, sample_data, self.yaml_content)
        
        print("✓ Mapping completed successfully")
        
        return self.mapping
    
    def display_mapping(self):
        """Display the mapping summary"""
        if self.mapping is None:
            raise ValueError("No mapping available. Call perform_mapping() first.")
        
        summary = self.mapper.get_mapping_summary(self.mapping)
        print(summary)
    
    def save_mapping(self, output_path: str):
        """
        Save the mapping to a JSON file
        
        Args:
            output_path: Path to save the mapping JSON
        """
        if self.mapping is None:
            raise ValueError("No mapping available. Call perform_mapping() first.")
        
        import json
        output_path = Path(output_path)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.mapping, f, indent=2)
        
        print(f"✓ Mapping saved to {output_path}")
    
    def get_dataframe_info(self) -> str:
        """
        Get summary information about the loaded dataframe
        
        Returns:
            Formatted string with dataframe info
        """
        if self.df is None:
            return "No data loaded."
        
        info = f"\n{'='*60}\n"
        info += f"DATAFRAME INFORMATION\n"
        info += f"{'='*60}\n"
        info += f"Shape: {self.df.shape[0]} rows × {self.df.shape[1]} columns\n"
        info += f"Columns: {', '.join(self.df.columns.tolist())}\n"
        info += f"{'='*60}\n"
        
        return info


