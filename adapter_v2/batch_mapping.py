"""
Batch processor for mapping multiple files with automatic file descriptions
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Union
import json
from datetime import datetime
from .mapper import HeaderMapper
from .Datamapping import DataMappingPipeline


class BatchMappingPipeline:
    """
    Process multiple data files and generate mappings with file descriptions
    """
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1):
        """
        Initialize the batch pipeline
        
        Args:
            model: OpenAI model to use
            temperature: Temperature for LLM responses
        """
        self.mapper = HeaderMapper(model=model, temperature=temperature)
        self.model = model
        self.temperature = temperature
        self.results = {}
        self.file_descriptions = {}
        self.yaml_content = None
    
    def load_yaml_schema(self, yaml_path: str) -> str:
        """
        Load the YAML schema once for all files
        
        Args:
            yaml_path: Path to the YAML schema file
        
        Returns:
            YAML content as string
        """
        yaml_path = Path(yaml_path)
        
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML file not found: {yaml_path}")
        
        with open(yaml_path, 'r', encoding='utf-8') as f:
            self.yaml_content = f.read()
        
        print(f"✓ Loaded YAML schema from {yaml_path.name}")
        return self.yaml_content
    
    def process_files(
        self,
        file_paths: List[str],
        yaml_path: str,
        num_samples: int = 5,
        generate_descriptions: bool = True
    ) -> Dict[str, Dict]:
        """
        Process multiple files and generate mappings
        
        Args:
            file_paths: List of paths to data files (CSV/Excel)
            yaml_path: Path to the YAML schema
            num_samples: Number of sample rows to use for mapping
            generate_descriptions: Whether to generate file descriptions
        
        Returns:
            Dictionary with file paths as keys and results as values
        """
        # Load YAML schema once
        self.load_yaml_schema(yaml_path)
        
        print(f"\n{'='*80}")
        print(f"BATCH PROCESSING: {len(file_paths)} files")
        print(f"{'='*80}\n")
        
        self.results = {}
        
        for i, file_path in enumerate(file_paths, 1):
            print(f"[{i}/{len(file_paths)}] Processing: {file_path}")
            print("-" * 80)
            
            try:
                result = self._process_single_file(
                    file_path,
                    num_samples=num_samples,
                    generate_description=generate_descriptions
                )
                
                self.results[file_path] = result
                print(f"✓ Successfully processed {file_path}\n")
                
            except Exception as e:
                print(f"✗ Error processing {file_path}: {str(e)}\n")
                self.results[file_path] = {
                    "status": "error",
                    "error": str(e),
                    "mapping": None,
                    "description": None
                }
        
        return self.results
    
    def _process_single_file(
        self,
        file_path: str,
        num_samples: int = 5,
        generate_description: bool = True
    ) -> Dict:
        """
        Process a single file
        
        Args:
            file_path: Path to the data file
            num_samples: Number of samples for mapping
            generate_description: Whether to generate description
        
        Returns:
            Dictionary with mapping and metadata
        """
        file_path = Path(file_path)
        
        # Read the file
        pipeline = DataMappingPipeline(model=self.model, temperature=self.temperature)
        df = pipeline.read_data(str(file_path))
        
        # Get file statistics
        stats = {
            "rows": len(df),
            "columns": len(df.columns),
            "file_size_kb": file_path.stat().st_size / 1024,
            "file_type": file_path.suffix
        }
        
        # Generate file description
        description = None
        if generate_description:
            description = self._generate_file_description(df, file_path)
        
        # Get sample data
        sample_data = {}
        for column in df.columns:
            samples = df[column].dropna().head(num_samples).tolist()
            sample_data[column] = samples
        
        # Perform mapping
        headers = df.columns.tolist()
        mapping = self.mapper.map_headers(headers, sample_data, self.yaml_content, max_retries=3)
        
        # Calculate mapping statistics
        mapped_count = sum(1 for v in mapping.values() if v is not None)
        mapping_stats = {
            "total_columns": len(mapping),
            "mapped_columns": mapped_count,
            "unmapped_columns": len(mapping) - mapped_count,
            "mapping_rate": f"{(mapped_count / len(mapping) * 100):.1f}%"
        }
        
        return {
            "status": "success",
            "file_stats": stats,
            "description": description,
            "mapping": mapping,
            "mapping_stats": mapping_stats,
            "processed_at": datetime.now().isoformat()
        }
    
    def _generate_file_description(self, df: pd.DataFrame, file_path: Path) -> str:
        """
        Generate a natural language description of what the file contains
        
        Args:
            df: DataFrame loaded from the file
            file_path: Path to the file
        
        Returns:
            Natural language description
        """
        from openai import OpenAI
        import os
        
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Prepare file summary
        headers = df.columns.tolist()
        sample_data = {}
        for column in df.columns[:10]:  # First 10 columns
            samples = df[column].dropna().head(3).tolist()
            sample_data[column] = samples
        
        # Create prompt for file description
        prompt = f"""Analyze this data file and provide a concise, natural language description of what it contains.

File: {file_path.name}
Rows: {len(df)}
Columns: {len(df.columns)}

Headers: {', '.join(headers[:15])}{'...' if len(headers) > 15 else ''}

Sample data from first few columns:
"""
        
        for header, samples in list(sample_data.items())[:5]:
            sample_str = ", ".join([str(s) for s in samples])
            prompt += f"\n- {header}: [{sample_str}]"
        
        prompt += """

Provide a 2-3 sentence description that explains:
1. What type of data this file contains (e.g., customer orders, tariff rates, survey responses)
2. What the main entities or subjects are
3. What kind of information is captured

Be specific and informative. Do not include technical details about file format or structure."""
        
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a data analyst expert at understanding and describing datasets."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=150
            )
            
            description = response.choices[0].message.content.strip()
            return description
            
        except Exception as e:
            return f"Unable to generate description: {str(e)}"
    
    def save_results(self, output_path: str = "batch_mapping_results.json"):
        """
        Save all results to a JSON file
        
        Args:
            output_path: Path to save the results
        """
        output_path = Path(output_path)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Results saved to {output_path}")
    
    def generate_summary_report(self) -> str:
        """
        Generate a human-readable summary report
        
        Returns:
            Formatted summary string
        """
        report = f"\n{'='*80}\n"
        report += "BATCH MAPPING SUMMARY REPORT\n"
        report += f"{'='*80}\n\n"
        report += f"Total files processed: {len(self.results)}\n"
        
        successful = sum(1 for r in self.results.values() if r.get('status') == 'success')
        failed = len(self.results) - successful
        
        report += f"Successful: {successful}\n"
        report += f"Failed: {failed}\n"
        report += f"{'='*80}\n\n"
        
        for file_path, result in self.results.items():
            report += f"FILE: {file_path}\n"
            report += "-" * 80 + "\n"
            
            if result.get('status') == 'success':
                # File description
                if result.get('description'):
                    report += f"Description: {result['description']}\n\n"
                
                # Stats
                stats = result.get('file_stats', {})
                report += f"Rows: {stats.get('rows', 'N/A'):,}\n"
                report += f"Columns: {stats.get('columns', 'N/A')}\n"
                report += f"File size: {stats.get('file_size_kb', 0):.1f} KB\n\n"
                
                # Mapping stats
                mapping_stats = result.get('mapping_stats', {})
                report += f"Mapping results:\n"
                report += f"  - Total columns: {mapping_stats.get('total_columns', 'N/A')}\n"
                report += f"  - Mapped: {mapping_stats.get('mapped_columns', 'N/A')}\n"
                report += f"  - Unmapped: {mapping_stats.get('unmapped_columns', 'N/A')}\n"
                report += f"  - Mapping rate: {mapping_stats.get('mapping_rate', 'N/A')}\n\n"
                
                # Show some mappings
                mapping = result.get('mapping', {})
                if mapping:
                    report += "Sample mappings:\n"
                    mapped_items = [(k, v) for k, v in mapping.items() if v is not None][:5]
                    for source, target in mapped_items:
                        report += f"  - {source} → {target}\n"
                    
                    if len(mapped_items) < len([v for v in mapping.values() if v]):
                        report += f"  ... and {len([v for v in mapping.values() if v]) - len(mapped_items)} more\n"
            
            else:
                report += f"ERROR: {result.get('error', 'Unknown error')}\n"
            
            report += "\n"
        
        return report
    
    def get_results(self) -> Dict[str, Dict]:
        """
        Get the results dictionary
        
        Returns:
            Results dictionary with structure: {file_path: {mapping, description, stats}}
        """
        return self.results
    
    def get_file_descriptions(self) -> Dict[str, str]:
        """
        Get just the file descriptions
        
        Returns:
            Dictionary mapping file paths to descriptions
        """
        return {
            file_path: result.get('description', 'No description')
            for file_path, result in self.results.items()
        }
    
    def get_all_mappings(self) -> Dict[str, Dict]:
        """
        Get just the mappings for all files
        
        Returns:
            Dictionary mapping file paths to their column mappings
        """
        return {
            file_path: result.get('mapping', {})
            for file_path, result in self.results.items()
            if result.get('status') == 'success'
        }